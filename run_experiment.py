"""Run all methods on a shard of one split for ONE prompt style (default: base) and ONE history mode
(default: latest). Results go to results/<model>/<history_mode>/<prompt_style>/<split>/, where <model> is the
model's folder name (e.g. Qwen2.5-7B-Instruct). Other styles and history modes run only when requested.
The model is loaded from models/<model>/ if download_assets.py put it there, otherwise from --model_name.

History modes (how earlier attempts are shown in reflection / repair rounds):
    (default)       latest:       one user message: initial prompt + Latest Code + method prompt  -> results/latest
    --flat-history  flat_history: one user message: initial prompt + Previous Code 1..n + method prompt
                                                                                                  -> results/flat_history
    --full-history  full_history: the full multi-turn conversation (assistant turns)              -> results/full_history

Examples:
    python run_experiment.py --num_problems 10                          # pilot: base style, latest history
    python run_experiment.py --num_problems 10 --full-history           # pilot: full history
    python run_experiment.py --num_problems 10 --flat-history           # pilot: flat history
    python run_experiment.py --prompt_style style1 --split dev --num_problems 10
    python run_experiment.py --split dev --shard_index 0 --num_shards 4
    python run_experiment.py --prompt_style style2 --split eval --use_all_tests
"""
import argparse

from src.config import (ExperimentConfig, add_history_arguments, history_modes_from_arguments,
                        resolve_model_path)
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
    parser.add_argument("--model_name", default=default.model_name,
                        help="Hugging Face id (e.g. Qwen/Qwen2.5-7B-Instruct) or a local folder; an id is "
                             "loaded from models/<model>/ when that folder exists")
    parser.add_argument("--models_directory", default=default.models_directory,
                        help="where download_assets.py saves models (default: models)")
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
    parser.add_argument("--batch_size", type=int, default=default.batch_size,
                        help="sequences per generate() call (lower it if the GPU runs out of memory)")
    parser.add_argument("--bon_batch_size", type=int, default=default.bon_batch_size,
                        help="sequences per generate() call for best-of-N sampling (lower it for a larger model "
                             "or a smaller GPU)")
    parser.add_argument("--bon_n", type=int, default=default.bon_n)
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--data_directory", default=default.data_directory)
    parser.add_argument("--results_root", default=default.results_root)
    add_history_arguments(parser)        # --full-history / --flat-history (default: latest)
    return parser.parse_args()


def main() -> None:
    """Run single-shot, self-reflection, best-of-N, ReAct at every feedback level (and optionally
    use_all_tests) for this shard. Input: CLI args.
    Output: JSONL files in results/<model>/<history_mode>/<style>/<split>/."""
    arguments = parse_arguments()
    config = ExperimentConfig(
        model_name=arguments.model_name, prompt_style=arguments.prompt_style, split=arguments.split,
        data_directory=arguments.data_directory, results_root=arguments.results_root,
        num_problems=arguments.num_problems, seed=arguments.seed, max_new_tokens=arguments.max_new_tokens,
        batch_size=arguments.batch_size, bon_batch_size=arguments.bon_batch_size, bon_n=arguments.bon_n, max_rounds=arguments.max_rounds,
        use_all_tests_feedback_level=arguments.use_all_tests_feedback_level,
        history_mode=history_modes_from_arguments(arguments)[0])
    store = ResultStore(config.results_directory, arguments.shard_index)
    store.check_same_model(config.model_name)     # never resume into another model's results
    problems = load_problems(config.split, config.num_problems, config.seed, arguments.shard_index,
                             arguments.num_shards, config.data_directory)
    print(f"style={config.prompt_style} history={config.history_mode} split={config.split} shard "
          f"{arguments.shard_index}/{arguments.num_shards}: {len(problems)} problems | "
          f"test workers: {config.n_workers} | results: {config.results_directory}", flush=True)
    metadata_path = store.save_run_metadata(config, vars(arguments), arguments.num_shards)
    print(f"run settings saved to {metadata_path}", flush=True)
    if problems:   # show the round-0 prompt of the first problem in the job log
        print("--- sample round-0 prompt (first problem of this shard) ---\n"
              + format_chat(initial_messages(problems[0], config.prompt_style)) + "\n" + "-" * 55, flush=True)

    model_path = resolve_model_path(config.model_name, arguments.models_directory)
    print(f"loading model from {model_path}", flush=True)
    model = LocalCodeModel(model_path, config.max_new_tokens, config.batch_size)
    run_single_shot(model, problems, store, config)
    run_iterative(model, "reflection", problems, store, config)
    run_best_of_n(model, problems, store, config)
    for feedback_level in FEEDBACK_LEVELS:
        run_iterative(model, "react", problems, store, config, level=feedback_level)
    if arguments.use_all_tests:
        run_iterative(model, "react", problems, store, config, use_all_tests=True)


if __name__ == "__main__":
    main()
