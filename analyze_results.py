"""Analyse results/<history_mode>/<style>/<split>/ for every prompt style that has results. CPU only:
run it on the login node (no GPU needed).

    python analyze_results.py --results_root results --split dev --output_dir analysis                 # latest
    python analyze_results.py --full-history                  # full_history results
    python analyze_results.py --flat-history                  # flat_history results
    python analyze_results.py --all-histories                  # all three, plus a comparison against latest

Per style and history mode it writes summary / paired / matched-compute / inspection CSVs and three plots.
With --all-histories it also writes history_comparison_<style>_<split>_<mode>.csv: reflection and repair
of that history mode vs the default (latest), paired on the same problems."""
import argparse
import os
from typing import Dict

import pandas as pd

from src.analysis import (ResultsView, history_mode_table, inspection_list, matched_compute_table,
                          paired_table, plot_by_round, plot_compute_curves, summary_table)
from src.config import (DEFAULT_HISTORY_MODE, ExperimentConfig, add_history_arguments,
                        history_modes_from_arguments)
from src.data_loading import SPLIT_NAMES, load_problems
from src.prompts import PROMPT_STYLES


def analysis_output_dir(output_dir: str, history_mode: str, all_histories: bool) -> str:
    """Return the output folder for one history mode."""
    return os.path.join(output_dir, history_mode) if all_histories else output_dir


def analyse_one_view(view: ResultsView, prompt_style: str, history_mode: str,
                     arguments: argparse.Namespace, output_dir: str) -> None:
    """Print and save the tables and plots of one style under one history mode.

    Input:  view (ResultsView), prompt_style (str), history_mode (str), arguments (parsed CLI args).
    Output: None (CSV and PNG files in output_dir).
    """
    os.makedirs(output_dir, exist_ok=True)
    tag = f"{prompt_style}_{arguments.split}_{history_mode}"
    print(f"\n=========== prompt style: {prompt_style} | history: {history_mode} "
          f"(split: {arguments.split}) ===========")
    tables = {"summary": summary_table(view), "paired": paired_table(view),
              "matched_compute": matched_compute_table(view), "inspection": inspection_list(view)}
    for table_name, table in tables.items():
        if table.empty:
            continue
        table.to_csv(os.path.join(output_dir, f"{table_name}_{tag}.csv"))
        if table_name != "inspection":
            print(f"\n--- {table_name} ---")
            print(table.round(3).to_string())
    plot_by_round(view, arguments.max_rounds, "hidden", f"Hidden pass rate per round ({tag})",
                  "hidden pass rate", os.path.join(output_dir, f"hidden_by_round_{tag}.png"))
    plot_by_round(view, arguments.max_rounds, "overfit", f"Overfitting gap per round ({tag})",
                  "share passing visible but failing hidden",
                  os.path.join(output_dir, f"overfit_by_round_{tag}.png"))
    plot_compute_curves(view, arguments.max_rounds, os.path.join(output_dir, f"compute_{tag}.png"))


def main() -> None:
    """Print and save the analysis tables and plots. Input: CLI args. Output: files in output_dir."""
    default = ExperimentConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default=default.results_root)
    parser.add_argument("--data_directory", default=default.data_directory)
    parser.add_argument("--split", default="dev", choices=SPLIT_NAMES)
    parser.add_argument("--output_dir", default="analysis")
    parser.add_argument("--bon_n", type=int, default=default.bon_n)
    parser.add_argument("--max_rounds", type=int, default=default.max_rounds)
    add_history_arguments(parser, allow_all=True)       # default: latest
    arguments = parser.parse_args()
    history_modes = history_modes_from_arguments(arguments)
    os.makedirs(arguments.output_dir, exist_ok=True)

    all_problems = load_problems(arguments.split, 10**6, 0, data_directory=arguments.data_directory)
    problems_by_id = {problem.task_id: problem for problem in all_problems}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    for prompt_style in PROMPT_STYLES:
        views_by_mode: Dict[str, ResultsView] = {}
        for history_mode in history_modes:
            results_directory = os.path.join(arguments.results_root, history_mode, prompt_style, arguments.split)
            view = ResultsView(results_directory, problems_by_id, arguments.bon_n)
            if view.has("single_shot", None):
                views_by_mode[history_mode] = view
        if DEFAULT_HISTORY_MODE in views_by_mode:
            for other_mode in views_by_mode:
                if other_mode == DEFAULT_HISTORY_MODE:
                    continue
                comparison = history_mode_table(views_by_mode, DEFAULT_HISTORY_MODE, other_mode)
                if comparison.empty:
                    continue
                comparison.to_csv(os.path.join(
                    arguments.output_dir, f"history_comparison_{prompt_style}_{arguments.split}_{other_mode}.csv"))
                print(f"\n--- {prompt_style}: {other_mode} vs {DEFAULT_HISTORY_MODE} "
                      f"(difference = {other_mode} - {DEFAULT_HISTORY_MODE}) ---")
                print(comparison.to_string())
        for history_mode, view in views_by_mode.items():
            output_dir = analysis_output_dir(arguments.output_dir, history_mode, arguments.all_histories)
            analyse_one_view(view, prompt_style, history_mode, arguments, output_dir)


if __name__ == "__main__":
    main()
