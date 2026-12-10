"""Analysis helpers (ported from the team notebook). Everything reads result files only, so it
runs on a CPU (login node), with no GPU, while experiments are still running.

 * ResultsView: final answers, answers after round k, best-of-N for any N <= bon_n, repeat rate.
 * bootstrap_ci / paired_comparison: 95% bootstrap intervals over problems; methods are compared
   PAIRED on the same problems (also counts problems one method fixes and the other breaks).
 * summary / paired / matched-compute tables and the three standard plots."""
import ast
import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loading import CodingProblem
from src.hardcoding_detection import hardcoding_flags
from src.records import load_all_shards, results_name

# (label, method, feedback level)
METHOD_SPECS = [("single shot", "single_shot", None), ("self-reflection", "reflection", None),
                ("best-of-N", "best_of_n", None), ("ReAct (pass_fail)", "react", "pass_fail"),
                ("ReAct (traceback)", "react", "traceback"),
                ("ReAct (expected_vs_actual)", "react", "expected_vs_actual"),
                ("ReAct (all tests)", "react", "use_all_tests")]
ITERATIVE_SPECS = [spec for spec in METHOD_SPECS if spec[1] in ("reflection", "react")]
METHOD_COLORS = {"single shot": "#008300", "self-reflection": "#e87ba4", "best-of-N": "#2a78d6",
                 "ReAct (pass_fail)": "#eb6834", "ReAct (traceback)": "#1baf7a",
                 "ReAct (expected_vs_actual)": "#eda100", "ReAct (all tests)": "#7a4fd1"}


def bootstrap_ci(values, num_resamples: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% bootstrap interval over problems.

    Input:  values (array-like of 0/1 or numbers). Output: (mean, low, high).
    """
    array = np.asarray(values, dtype=float)
    resampled_means = np.random.default_rng(seed).choice(array, size=(num_resamples, len(array)),
                                                         replace=True).mean(axis=1)
    return array.mean(), np.percentile(resampled_means, 2.5), np.percentile(resampled_means, 97.5)


def format_ci(mean: float, low: float, high: float) -> str:
    """Text like '0.512 [0.440, 0.580]'. Input: mean, low, high. Output: str."""
    return f"{mean:.3f} [{low:.3f}, {high:.3f}]"


def paired_comparison(answers_a: pd.DataFrame, answers_b: pd.DataFrame, column: str = "hidden_all_pass") -> dict:
    """Compare method b against method a on the same problems.

    Input:  answers_a, answers_b (final-answer DataFrames), column (str) - boolean outcome.
    Output: dict with problems, difference (b - a), 95% CI, problems fixed and broken by b.
    """
    merged = answers_a[["task_id", column]].merge(answers_b[["task_id", column]], on="task_id",
                                                  suffixes=("_a", "_b"))
    values_a = merged[f"{column}_a"].astype(float).to_numpy()
    values_b = merged[f"{column}_b"].astype(float).to_numpy()
    difference, low, high = bootstrap_ci(values_b - values_a)
    return {"problems": len(merged), "difference": difference, "95% CI low": low, "95% CI high": high,
            "fixed by b": int(((values_b == 1) & (values_a == 0)).sum()),
            "broken by b": int(((values_b == 0) & (values_a == 1)).sum())}


def code_fingerprint(code: str) -> str:
    """Formatting-independent identity of code. Input: code (str). Output: str."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.dump(ast.parse(code))
    except SyntaxError:
        return " ".join(code.split())


class ResultsView:
    """Read-only access to one results/<style>/<split> folder, restricted to known problems."""

    def __init__(self, results_directory, problems_by_id: Dict[str, CodingProblem], bon_n: int):
        """Input: results_directory (Path), problems_by_id (dict), bon_n (int). Output: None."""
        self.results_directory = results_directory
        self.problems_by_id = problems_by_id
        self.bon_n = bon_n
        self._cache: Dict[str, List[dict]] = {}

    def records(self, name: str) -> List[dict]:
        """All shards' records of a result set (cached). Input: name (str). Output: List[dict]."""
        if name not in self._cache:
            self._cache[name] = [record for record in load_all_shards(self.results_directory, name)
                                 if record["task_id"] in self.problems_by_id]
        return self._cache[name]

    def has(self, method: str, level: Optional[str]) -> bool:
        """True if results exist. Input: method (str), level (str or None). Output: bool."""
        return bool(self.records(results_name(method, level)))

    def trajectories(self, method: str, level: Optional[str] = None) -> Dict[str, List[dict]]:
        """task_id -> attempts, single-shot first. Input: method, level. Output: dict."""
        trajectories = {record["task_id"]: [record] for record in self.records("single_shot")}
        if method != "single_shot":
            for record in sorted(self.records(results_name(method, level)), key=lambda item: item["round"]):
                if record["task_id"] in trajectories:
                    trajectories[record["task_id"]].append(record)
        return trajectories

    def answers_after_round(self, method: str, level: Optional[str], round_limit: int) -> pd.DataFrame:
        """Each problem's answer if the method had stopped after `round_limit`, with cumulative tokens.

        Input:  method (str), level (str or None), round_limit (int). Output: DataFrame.
        """
        rows = []
        for history in self.trajectories(method, level).values():
            used = history[:round_limit + 1]
            rows.append(dict(used[-1], rounds=len(used) - 1,
                             total_tokens=sum(item["prompt_tokens"] + item["completion_tokens"] for item in used),
                             total_seconds=sum(item["gen_seconds"] for item in used)))
        return pd.DataFrame(rows)

    def best_of_n_answers(self, n: int) -> pd.DataFrame:
        """Best-of-N: the first of the first n samples passing the visible tests (else sample 0).

        Input:  n (int) <= bon_n. Output: DataFrame (one row per problem, total tokens of n samples).
        """
        samples_by_task: Dict[str, List[dict]] = {}
        for record in sorted(self.records("best_of_n"), key=lambda item: item["sample"]):
            if record["sample"] < n:
                samples_by_task.setdefault(record["task_id"], []).append(record)
        rows = []
        for samples in samples_by_task.values():
            chosen = next((sample for sample in samples if sample["visible_all_pass"]), samples[0])
            rows.append(dict(chosen, rounds=0,
                             total_tokens=sum(s["prompt_tokens"] + s["completion_tokens"] for s in samples)))
        return pd.DataFrame(rows)

    def final_answers(self, method: str, level: Optional[str] = None, n: Optional[int] = None) -> pd.DataFrame:
        """One row per problem: the method's final answer plus its total token cost.

        Input:  method (str) - single_shot | reflection | react | best_of_n, level, n (best-of-N size).
        Output: DataFrame (empty if there are no results).
        """
        if not self.has(method, level):
            return pd.DataFrame()
        if method == "best_of_n":
            return self.best_of_n_answers(n or self.bon_n)
        if method == "single_shot":
            return pd.DataFrame(
                [dict(record, rounds=0, total_tokens=record["prompt_tokens"] + record["completion_tokens"],
                      total_seconds=record["gen_seconds"]) for record in self.records("single_shot")])
        return self.answers_after_round(method, level, 10**6)

    def repeat_stats(self, method: str, level: Optional[str] = None) -> dict:
        """Share of rounds whose code repeats an earlier round of the same problem (model is stuck).

        Input:  method, level. Output: dict(rounds, repeated, repeat rate).
        """
        rounds = repeated = 0
        for history in self.trajectories(method, level).values():
            seen = {code_fingerprint(history[0]["code"])}
            for record in history[1:]:
                fingerprint = code_fingerprint(record["code"])
                rounds += 1
                repeated += fingerprint in seen
                seen.add(fingerprint)
        return {"rounds": rounds, "repeated": repeated, "repeat rate": repeated / rounds if rounds else float("nan")}


def summary_table(view: ResultsView) -> pd.DataFrame:
    """One row per method: pass rates, overfitting gap split, hard-coding, repair rate, repeat rate, cost.

    Input:  view (ResultsView). Output: DataFrame indexed by method label.
    """
    single_shot = view.final_answers("single_shot")
    failed_at_single_shot = (set(single_shot.query("not hidden_all_pass")["task_id"])
                             if not single_shot.empty else set())
    rows = {}
    for label, method, level in METHOD_SPECS:
        answers = view.final_answers(method, level)
        if answers.empty:
            continue
        answers = answers.copy()
        answers["flags"] = [hardcoding_flags(code, view.problems_by_id[task_id])
                            for code, task_id in zip(answers["code"], answers["task_id"])]
        answers["hard_coded"] = answers["flags"].map(bool)
        overfit = answers["visible_all_pass"] & ~answers["hidden_all_pass"]
        repair_rate = (answers[answers["task_id"].isin(failed_at_single_shot)]["hidden_all_pass"].mean()
                       if method != "single_shot" else float("nan"))
        rows[label] = {
            "problems": len(answers),
            "hidden pass [95% CI]": format_ci(*bootstrap_ci(answers["hidden_all_pass"])),
            "visible pass": answers["visible_all_pass"].mean(),
            "standard pass (visible+hidden)": answers["standard_all_pass"].mean(),
            "overfit gap": overfit.mean(),
            "  of which hard-coded": (overfit & answers["hard_coded"]).mean(),
            "  of which other": (overfit & ~answers["hard_coded"]).mean(),
            "hard-coded (all answers)": answers["hard_coded"].mean(),
            "repair rate": repair_rate,
            "repeat rate": (view.repeat_stats(method, level)["repeat rate"] if method in ("react", "reflection")
                            else float("nan")),
            "mean rounds": answers["rounds"].mean(), "mean tokens": answers["total_tokens"].mean(),
            "uses hidden tests as feedback": level == "use_all_tests"}
    return pd.DataFrame(rows).T


def paired_table(view: ResultsView) -> pd.DataFrame:
    """Paired hidden-pass comparisons: every ReAct level vs single shot and vs self-reflection.

    Input:  view (ResultsView). Output: DataFrame, one row per comparison.
    """
    answers = {label: view.final_answers(method, level) for label, method, level in METHOD_SPECS}
    answers = {label: frame for label, frame in answers.items() if not frame.empty}
    rows = {}
    for label, _, _ in METHOD_SPECS:
        if not label.startswith("ReAct") or label not in answers:
            continue
        for baseline in ("single shot", "self-reflection"):
            if baseline in answers:
                rows[f"{label} vs {baseline}"] = paired_comparison(answers[baseline], answers[label])
    return pd.DataFrame(rows).T.round(3)


def matched_compute_table(view: ResultsView) -> pd.DataFrame:
    """Each iterative method vs best-of-N at the smallest N that costs at least as many tokens.

    Input:  view (ResultsView). Output: DataFrame (empty without best-of-N results).
    """
    if not view.has("best_of_n", None):
        return pd.DataFrame()
    bon_by_n = {n: view.best_of_n_answers(n) for n in range(1, view.bon_n + 1)}
    rows = {}
    for label, method, level in ITERATIVE_SPECS:
        answers = view.final_answers(method, level)
        if answers.empty:
            continue
        budget = answers["total_tokens"].mean()
        matched_n = next((n for n, frame in bon_by_n.items() if frame["total_tokens"].mean() >= budget), view.bon_n)
        comparison = paired_comparison(bon_by_n[matched_n], answers)
        rows[label] = {"mean tokens": budget, "matched best-of-N": matched_n,
                       "best-of-N tokens": bon_by_n[matched_n]["total_tokens"].mean(),
                       "best-of-N hidden pass": bon_by_n[matched_n]["hidden_all_pass"].mean(),
                       "method hidden pass": answers["hidden_all_pass"].mean(), **comparison}
    return pd.DataFrame(rows).T.round(3)


def history_mode_table(views_by_mode: Dict[str, ResultsView], baseline_mode: str, other_mode: str) -> pd.DataFrame:
    """Reflection and ReAct repair under two history modes, paired on the same problems.

    Input:  views_by_mode (dict mode -> ResultsView), baseline_mode (str), other_mode (str).
    Output: DataFrame, one row per method: hidden pass rate and mean total tokens in each mode, then the
            paired difference (other_mode - baseline_mode) with its 95% CI and the problems fixed /
            broken by other_mode. Empty if either mode has no iterative results.
    """
    rows = {}
    for label, method, level in ITERATIVE_SPECS:
        baseline_answers = views_by_mode[baseline_mode].final_answers(method, level)
        other_answers = views_by_mode[other_mode].final_answers(method, level)
        if baseline_answers.empty or other_answers.empty:
            continue
        rows[label] = {f"hidden pass ({baseline_mode})": baseline_answers["hidden_all_pass"].mean(),
                       f"hidden pass ({other_mode})": other_answers["hidden_all_pass"].mean(),
                       f"mean tokens ({baseline_mode})": baseline_answers["total_tokens"].mean(),
                       f"mean tokens ({other_mode})": other_answers["total_tokens"].mean(),
                       **paired_comparison(baseline_answers, other_answers)}
    return pd.DataFrame(rows).T.round(3)


def inspection_list(view: ResultsView) -> pd.DataFrame:
    """Final answers that are flagged as hard-coded or overfit (read them manually).

    Input:  view (ResultsView). Output: DataFrame with condition, task, flags and code.
    """
    rows = []
    for label, method, level in METHOD_SPECS:
        answers = view.final_answers(method, level)
        for _, record in answers.iterrows() if not answers.empty else []:
            flags = hardcoding_flags(record["code"], view.problems_by_id[record["task_id"]])
            overfit = bool(record["visible_all_pass"] and not record["hidden_all_pass"])
            if flags or overfit:
                rows.append({"condition": label, "task_id": record["task_id"], "overfit": overfit,
                             "flags": "; ".join(flags), "code": record["code"]})
    return pd.DataFrame(rows)


def plot_by_round(view: ResultsView, max_rounds: int, metric: str, title: str, y_label: str, output_path: str) -> None:
    """Metric after each round for every multi-round method.

    Input:  view, max_rounds (int), metric (str) - 'hidden' or 'overfit', title, y_label, output_path.
    Output: PNG file.
    """
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for label, method, level in ITERATIVE_SPECS:
        if not view.has(method, level):
            continue
        rounds = list(range(max_rounds + 1))
        values = []
        for round_limit in rounds:
            answers = view.answers_after_round(method, level, round_limit)
            values.append(answers["hidden_all_pass"].mean() if metric == "hidden"
                          else (answers["visible_all_pass"] & ~answers["hidden_all_pass"]).mean())
        axis.plot(rounds, values, color=METHOD_COLORS[label], linewidth=2, marker="o", label=label)
    axis.set_title(title, loc="left")
    axis.set_xlabel("round (0 = single shot)")
    axis.set_ylabel(y_label)
    axis.grid(True, color="#e6e5e1")
    axis.legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_compute_curves(view: ResultsView, max_rounds: int, output_path: str) -> None:
    """Hidden pass rate against mean tokens per problem for every method (equal-compute view).

    Input:  view, max_rounds (int), output_path (str). Output: PNG file.
    """
    figure, axis = plt.subplots(figsize=(7.5, 5.0))
    for label, method, level in ITERATIVE_SPECS:
        if view.has(method, level):
            points = [(frame["total_tokens"].mean(), frame["hidden_all_pass"].mean())
                      for frame in (view.answers_after_round(method, level, k) for k in range(max_rounds + 1))]
            axis.plot(*zip(*points), color=METHOD_COLORS[label], linewidth=2, marker="o", label=label)
    if view.has("best_of_n", None):
        points = [(frame["total_tokens"].mean(), frame["hidden_all_pass"].mean())
                  for frame in (view.best_of_n_answers(n) for n in range(1, view.bon_n + 1))]
        axis.plot(*zip(*points), color=METHOD_COLORS["best-of-N"], linewidth=2, marker="o",
                  label=f"best-of-N (N = 1..{view.bon_n})")
    single_shot = view.final_answers("single_shot")
    if not single_shot.empty:
        axis.plot([single_shot["total_tokens"].mean()], [single_shot["hidden_all_pass"].mean()], marker="D",
                  color=METHOD_COLORS["single shot"], linestyle="none", label="single shot")
    axis.set_title("Hidden pass rate vs. compute", loc="left")
    axis.set_xlabel("mean tokens per problem (prompt + completion)")
    axis.set_ylabel("hidden pass rate")
    axis.grid(True, color="#e6e5e1")
    axis.legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
