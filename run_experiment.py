"""Run all methods on a shard of one split for ONE prompt style (default: base). Results go to
results/<prompt_style>/<split>/ (base, style1 or style2). Other styles run only when requested.

Examples:
    python run_experiment.py --num_problems 10                                        # pilot, base style
    python run_experiment.py --prompt_style style1 --split dev --num_problems 10      # pilot, style1
    python run_experiment.py --split dev --shard_index 0 --num_shards 4               # base, one shard
    python run_experiment.py --prompt_style style2 --split eval --use_all_tests
"""
import argparse

from src.config import ExperimentConfig
from src.data_loading import SPLIT_NAMES, load_problems
from src.experiments import run_best_of_n, run_iterative, run_single_shot
from src.feedback import FEEDBACK_LEVELS
from src.language_model import LocalCodeModel
from src.prompts import PROMPT_STYLES, format_chat, initial_messages
from src.records import ResultStore


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options. Input: none (sys.argv). Output: argparse.Namespace."""
    default = ExperimentConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default=default.model_name)
    parser.add_argument("--prompt_style", default=default.prompt_style, choices=PROMPT_STYLES,
                        help="prompt style to run (default: base; style1 / style2 only when requested)")
    parser.add_argument("--split", default=default.split, choices=SPLIT_NAMES,
                        help="dev = 90%% of problems for development/main runs; eval = held-out 10%%")
    parser.add_argument("--use_all_tests", action="store_true",
                        help="add the extra condition that feeds back visible AND hidden tests")
    parser.add_argument("--use_all_tests_feedback_level", default=default.use_all_tests_feedback_level,
                        choices=FEEDBACK_LEVELS)
    parser.add_argument("--num_problems", type=int, default=default.num_problems)
    parser.add_argument("--max_rounds", type=int, default=default.max_rounds)
    parser.add_argument("--max_new_tokens", type=int, default=default.max_new_tokens)
    parser.add_argument("--batch_size", type=int, default=default.batch_size)
    parser.add_argument("--bon_n", type=int, default=default.bon_n)
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--data_directory", default=default.data_directory)
    parser.add_argument("--results_root", default=default.results_root)
    return parser.parse_args()


def main() -> None:
    """Run single-shot, self-reflection, best-of-N, ReAct at every feedback level (and optionally
    use_all_tests) for this shard. Input: CLI args. Output: JSONL files in results/<style>/<split>/."""
    arguments = parse_arguments()
    config = ExperimentConfig(
        model_name=arguments.model_name, prompt_style=arguments.prompt_style, split=arguments.split,
        data_directory=arguments.data_directory, results_root=arguments.results_root,
        num_problems=arguments.num_problems, seed=arguments.seed, max_new_tokens=arguments.max_new_tokens,
        batch_size=arguments.batch_size, bon_n=arguments.bon_n, max_rounds=arguments.max_rounds,
        use_all_tests_feedback_level=arguments.use_all_tests_feedback_level)
    store = ResultStore(config.results_directory, arguments.shard_index)
    problems = load_problems(config.split, config.num_problems, config.seed, arguments.shard_index,
                             arguments.num_shards, config.data_directory)
    print(f"style={config.prompt_style} split={config.split} shard {arguments.shard_index}/"
          f"{arguments.num_shards}: {len(problems)} problems | test workers: {config.n_workers}", flush=True)
    metadata_path = store.save_run_metadata(config, vars(arguments), arguments.num_shards)
    print(f"run settings saved to {metadata_path}", flush=True)
    if problems:   # show the BASE prompt of the first problem in the job log
        print("--- sample BASE prompt (first problem of this shard) ---\n"
              + format_chat(initial_messages(problems[0], config.prompt_style)) + "\n" + "-" * 55, flush=True)

    model = LocalCodeModel(config.model_name, config.max_new_tokens, config.batch_size)
    run_single_shot(model, problems, store, config)
    run_iterative(model, "reflection", problems, store, config)
    run_best_of_n(model, problems, store, config)
    for feedback_level in FEEDBACK_LEVELS:
        run_iterative(model, "react", problems, store, config, level=feedback_level)
    if arguments.use_all_tests:
        run_iterative(model, "react", problems, store, config, use_all_tests=True)


if __name__ == "__main__":
    main()
