"""Analyse results/<style>/<split>/ for every prompt style that has results. CPU only: run it
on the login node (no GPU needed).

    python analyze_results.py --results_root results --split dev --output_dir analysis

Per style it writes summary / paired / matched-compute / inspection CSVs and three plots."""
import argparse
import os

import pandas as pd

from src.analysis import (ResultsView, inspection_list, matched_compute_table, paired_table,
                          plot_by_round, plot_compute_curves, summary_table)
from src.config import ExperimentConfig
from src.data_loading import SPLIT_NAMES, load_problems
from src.prompts import PROMPT_STYLES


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
    arguments = parser.parse_args()
    os.makedirs(arguments.output_dir, exist_ok=True)

    all_problems = load_problems(arguments.split, 10**6, 0, data_directory=arguments.data_directory)
    problems_by_id = {problem.task_id: problem for problem in all_problems}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    for prompt_style in PROMPT_STYLES:
        results_directory = os.path.join(arguments.results_root, prompt_style, arguments.split)
        view = ResultsView(results_directory, problems_by_id, arguments.bon_n)
        if not view.has("single_shot", None):
            continue
        tag = f"{prompt_style}_{arguments.split}"
        print(f"\n=================== prompt style: {prompt_style} (split: {arguments.split}) ===================")
        tables = {"summary": summary_table(view), "paired": paired_table(view),
                  "matched_compute": matched_compute_table(view), "inspection": inspection_list(view)}
        for table_name, table in tables.items():
            if table.empty:
                continue
            table.to_csv(os.path.join(arguments.output_dir, f"{table_name}_{tag}.csv"))
            if table_name != "inspection":
                print(f"\n--- {table_name} ---")
                print(table.round(3).to_string())
        plot_by_round(view, arguments.max_rounds, "hidden", f"Hidden pass rate per round ({tag})",
                      "hidden pass rate", os.path.join(arguments.output_dir, f"hidden_by_round_{tag}.png"))
        plot_by_round(view, arguments.max_rounds, "overfit", f"Overfitting gap per round ({tag})",
                      "share passing visible but failing hidden",
                      os.path.join(arguments.output_dir, f"overfit_by_round_{tag}.png"))
        plot_compute_curves(view, arguments.max_rounds, os.path.join(arguments.output_dir, f"compute_{tag}.png"))


if __name__ == "__main__":
    main()
