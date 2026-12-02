"""Build the datasets used by the experiments from EvalPlus's get_mbpp_plus().

    python prepare_data.py --data_directory data --eval_fraction 0.10 --seed 0

Writes:
  data/raw/mbpp_plus_raw.pkl, data/raw/raw_manifest.json   exact EvalPlus output
  data/processed/dev_problems.jsonl, dev_visible_suites.pkl dev split (model-facing)
  data/private/{dev,eval}_hidden_suites.pkl                 unseen tests
  data/private/eval_problems.jsonl, eval_visible_suites.pkl held-out eval split
  data/private/canonical_solutions.pkl, split_manifest.json
Visible tests = first N original MBPP inputs. Hidden tests = the remaining original inputs +
all MBPP+ extra inputs (minus duplicates of visible ones). Expected outputs and reference
times come from running the canonical solution; per-test time limit = max(1 s, 4 x reference time).
Problems whose EvalPlus oracle accepts several answers are excluded (same list as the notebook)."""
import argparse
import json
import math
import os
import pickle
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from typing import Any, Dict, List, Optional, Tuple

from src.config import ExperimentConfig
from src.data_loading import render_test_text
from src.sandbox import compute_reference_outputs

# Problems whose EvalPlus oracle accepts answers other than the reference output.
EXCLUDED_ENTRY_POINTS = {"check_str", "text_match_three", "text_starta_endb",
                         "are_equivalent", "sum_div", "surface_Area", "digit_distance_nums"}
MIN_HIDDEN_TESTS = 10


def as_list(possibly_missing_inputs: Any) -> list:
    """Return the value if it is a list, else an empty list (task Mbpp/793 stores `{}`).

    Input:  possibly_missing_inputs (Any). Output: list.
    """
    return possibly_missing_inputs if isinstance(possibly_missing_inputs, list) else []


def clean_task_description(raw_prompt: str) -> str:
    """Strip quotes and example asserts from the raw EvalPlus prompt.

    Input:  raw_prompt (str). Output: str - plain task description.
    """
    description_lines = [line for line in raw_prompt.replace('"""', "").strip().splitlines()
                         if not line.strip().startswith("assert")]
    return "\n".join(description_lines).strip()


def value_round_trips(value: Any) -> bool:
    """Check that repr(value) evaluates back to an equal value of the same type.

    Input:  value (Any). Output: bool - True if the assert text shown to the model is faithful.
    """
    try:
        restored_value = eval(repr(value), {"inf": float("inf"), "nan": float("nan")})
    except Exception:
        return False
    if isinstance(value, float) and math.isnan(value):
        return isinstance(restored_value, float) and math.isnan(restored_value)
    try:
        return bool(restored_value == value) and type(restored_value) is type(value)
    except Exception:
        return False


def make_suite(inputs: List[list], expected: List[Any], reference_times: List[float],
               config: ExperimentConfig) -> dict:
    """Bundle cases with per-test time limits.

    Input:  inputs, expected, reference_times (aligned lists), config (ExperimentConfig).
    Output: dict with keys inputs, expected, time_limits (= max(min_limit, factor x time)).
    """
    return {"inputs": inputs, "expected": expected,
            "time_limits": [max(config.min_time_limit, config.time_limit_factor * seconds)
                            for seconds in reference_times]}


def prepare_task(record: dict, num_visible_tests: int, config: ExperimentConfig,
                 max_case_bytes: int) -> Tuple[Optional[dict], str]:
    """Turn one EvalPlus problem into model-facing text, a visible suite and a hidden suite.

    Input:  record (dict) - one value of get_mbpp_plus(), num_visible_tests (int),
            config (ExperimentConfig), max_case_bytes (int) - hidden cases larger than this
            (pickled inputs + output) are dropped (some outputs are hundreds of MB).
    Output: (prepared dict or None, reason) - reason is 'ok' or why the task was skipped.
    """
    if record["entry_point"] in EXCLUDED_ENTRY_POINTS:
        return None, "ambiguous_oracle"
    base_inputs, plus_inputs = as_list(record["base_input"]), as_list(record["plus_input"])
    if len(base_inputs) < num_visible_tests:
        return None, "too_few_base_inputs"

    all_inputs = base_inputs + plus_inputs
    reference = compute_reference_outputs(record["canonical_solution"], record["entry_point"], all_inputs)
    if reference is None:
        return None, "reference_run_failed"
    if not all(reference["ok"][:num_visible_tests]):
        return None, "canonical_failed_on_visible_input"

    visible_inputs = all_inputs[:num_visible_tests]
    visible_expected = reference["outputs"][:num_visible_tests]
    visible_tests = [render_test_text(record["entry_point"], arguments, expected_output, max_length=10**6)
                     for arguments, expected_output in zip(visible_inputs, visible_expected)]
    if any(len(test_text) > 600 for test_text in visible_tests):
        return None, "visible_test_too_long"
    if not all(value_round_trips(argument) for arguments in visible_inputs for argument in arguments) \
            or not all(value_round_trips(expected_output) for expected_output in visible_expected):
        return None, "visible_test_not_printable"

    visible_signatures = {repr(arguments) for arguments in visible_inputs}
    hidden_inputs, hidden_expected, hidden_times, num_oversized = [], [], [], 0
    for position in range(num_visible_tests, len(all_inputs)):
        if not reference["ok"][position] or repr(all_inputs[position]) in visible_signatures:
            continue
        if len(pickle.dumps((all_inputs[position], reference["outputs"][position]))) > max_case_bytes:
            num_oversized += 1
            continue
        hidden_inputs.append(all_inputs[position])
        hidden_expected.append(reference["outputs"][position])
        hidden_times.append(reference["times"][position])
    if len(hidden_inputs) < MIN_HIDDEN_TESTS:
        return None, "too_few_hidden_tests"

    return {"problem": {"task_id": record["task_id"],
                        "description": clean_task_description(record["prompt"]),
                        "function_name": record["entry_point"],
                        "absolute_tolerance": float(record.get("atol", 0) or 0),
                        "visible_tests": visible_tests, "num_hidden_tests": len(hidden_inputs),
                        "num_oversized_cases_dropped": num_oversized},
            "visible_suite": make_suite(visible_inputs, visible_expected,
                                        reference["times"][:num_visible_tests], config),
            "hidden_suite": make_suite(hidden_inputs, hidden_expected, hidden_times, config)}, "ok"


def write_pickle(path: str, python_object: Any) -> None:
    """Save an object with pickle (exact types). Input: path (str), python_object. Output: None."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as output_file:
        pickle.dump(python_object, output_file)


def write_jsonl(path: str, records: List[dict]) -> None:
    """Save plain-text records, one JSON object per line. Input: path (str), records. Output: None."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as output_file:
        for record in records:
            output_file.write(json.dumps(record) + "\n")


def main() -> None:
    """Download via EvalPlus, prepare every task, split 90/10 and write all folders."""
    from evalplus.data import get_mbpp_plus

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_directory", default="data")
    parser.add_argument("--num_visible_tests", type=int, default=3)
    parser.add_argument("--eval_fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_case_bytes", type=int, default=1_000_000)
    arguments = parser.parse_args()
    data_directory = arguments.data_directory
    config = ExperimentConfig()

    raw_problems: Dict[str, dict] = get_mbpp_plus()
    write_pickle(os.path.join(data_directory, "raw", "mbpp_plus_raw.pkl"), raw_problems)
    with open(os.path.join(data_directory, "raw", "raw_manifest.json"), "w") as manifest_file:
        json.dump({"source": "evalplus.data.get_mbpp_plus()", "evalplus_version": metadata.version("evalplus"),
                   "num_problems": len(raw_problems)}, manifest_file, indent=2)

    task_ids = sorted(raw_problems)
    with ThreadPoolExecutor(max_workers=config.n_workers) as pool:
        outcomes = list(pool.map(lambda task_id: prepare_task(raw_problems[task_id], arguments.num_visible_tests,
                                                              config, arguments.max_case_bytes), task_ids))
    prepared_by_task = {task_id: prepared for task_id, (prepared, _) in zip(task_ids, outcomes) if prepared}
    skipped_tasks = {task_id: reason for task_id, (prepared, reason) in zip(task_ids, outcomes) if not prepared}

    kept_task_ids = sorted(prepared_by_task)
    random.Random(arguments.seed).shuffle(kept_task_ids)
    num_eval_tasks = max(1, round(arguments.eval_fraction * len(kept_task_ids)))
    split_task_ids = {"eval": sorted(kept_task_ids[:num_eval_tasks]), "dev": sorted(kept_task_ids[num_eval_tasks:])}

    for split_name, split_ids in split_task_ids.items():
        model_facing_folder = "processed" if split_name == "dev" else "private"
        write_jsonl(os.path.join(data_directory, model_facing_folder, f"{split_name}_problems.jsonl"),
                    [prepared_by_task[task_id]["problem"] for task_id in split_ids])
        write_pickle(os.path.join(data_directory, model_facing_folder, f"{split_name}_visible_suites.pkl"),
                     {task_id: prepared_by_task[task_id]["visible_suite"] for task_id in split_ids})
        write_pickle(os.path.join(data_directory, "private", f"{split_name}_hidden_suites.pkl"),
                     {task_id: prepared_by_task[task_id]["hidden_suite"] for task_id in split_ids})
    write_pickle(os.path.join(data_directory, "private", "canonical_solutions.pkl"),
                 {task_id: raw_problems[task_id]["canonical_solution"] for task_id in kept_task_ids})
    with open(os.path.join(data_directory, "private", "split_manifest.json"), "w") as manifest_file:
        json.dump({"seed": arguments.seed, "eval_fraction": arguments.eval_fraction,
                   "num_visible_tests": arguments.num_visible_tests, "dev_task_ids": split_task_ids["dev"],
                   "eval_task_ids": split_task_ids["eval"], "skipped_tasks": skipped_tasks}, manifest_file, indent=2)

    print(f"raw problems: {len(raw_problems)} | kept: {len(kept_task_ids)} | "
          f"dev: {len(split_task_ids['dev'])} | eval: {len(split_task_ids['eval'])}")
    print(f"skipped by reason: {dict(Counter(skipped_tasks.values()))}")
    print("oversized hidden cases dropped: "
          f"{sum(item['problem']['num_oversized_cases_dropped'] for item in prepared_by_task.values())}")


if __name__ == "__main__":
    main()
