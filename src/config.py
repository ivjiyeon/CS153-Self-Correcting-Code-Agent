"""One configuration object shared by every module (replaces the notebook's global CFG)."""
import argparse
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# How earlier attempts are shown to the model in reflection / repair rounds (results of each mode
# go to their own folder: results/<history_mode>/<prompt_style>/<split>/):
#   latest       - ONE user message: initial prompt + Latest Code + method prompt           (default)
#   flat_history - ONE user message: initial prompt + Previous Code 1..n + method prompt  (--flat-history)
#   full_history - the full multi-turn conversation: every attempt as an assistant turn   (--full-history)
HISTORY_MODES = ["latest", "full_history", "flat_history"]
DEFAULT_HISTORY_MODE = "latest"


def model_identity(model_name: str) -> str:
    """Name that identifies a model whether it is given as a Hugging Face id, a local folder or a path
    into the Hugging Face cache (.../models--Qwen--Qwen2.5-7B-Instruct/snapshots/<hash>).

    Input:  model_name (str). Output: str, e.g. 'Qwen/Qwen2.5-7B-Instruct'.
    """
    cached = re.search(r"models--([^/\\]+)--([^/\\]+)", model_name)
    return f"{cached.group(1)}/{cached.group(2)}" if cached else model_name.rstrip("/\\")


def model_slug(model_name: str) -> str:
    """Folder name of a model: the last part of its identity. The results of a model live in
    results/<slug>/... and its analysis in analysis/<slug>/...; its files are downloaded to models/<slug>/.

    Input:  model_name (str) - a Hugging Face id, a local path, or a slug itself.
    Output: str, e.g. 'Qwen2.5-7B-Instruct' for 'Qwen/Qwen2.5-7B-Instruct' or 'models/Qwen2.5-7B-Instruct'.
    """
    return model_identity(model_name).replace("\\", "/").split("/")[-1] or "model"


def resolve_model_path(model_name: str, models_directory: str) -> str:
    """Where to load a model from: an existing local folder as given; otherwise the copy that
    download_assets.py put in models/<slug>/ if it exists; otherwise the name unchanged (a Hugging
    Face id, loaded from the Hugging Face cache or the internet).

    Input:  model_name (str), models_directory (str). Output: str (a local folder, or the id).
    """
    if os.path.isdir(model_name):
        return model_name
    downloaded_copy = Path(models_directory) / model_slug(model_name)
    return str(downloaded_copy) if downloaded_copy.is_dir() else model_name


def add_history_arguments(parser: argparse.ArgumentParser, allow_all: bool = False) -> None:
    """Add the history options to a parser: nothing = latest, --full-history, --flat-history
    (and --all-histories when allow_all). They exclude each other.

    Input:  parser (ArgumentParser), allow_all (bool). Output: None (the parser is changed in place).
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full-history", action="store_true",
                       help="full_history: show the whole conversation (all attempts and method prompts)")
    group.add_argument("--flat-history", action="store_true",
                       help="flat_history: one user message with the initial prompt, Previous Code 1..n "
                            "and the method prompt (default without a flag: latest = same format, newest code only)")
    if allow_all:
        group.add_argument("--all-histories", action="store_true", help="every history mode")
    # with none of these flags the default is 'latest': only the latest attempt is shown


def history_modes_from_arguments(arguments: argparse.Namespace) -> List[str]:
    """Read the options added by add_history_arguments.

    Input:  arguments (parsed args). Output: List[str] of history modes (one, or all of them).
    """
    if getattr(arguments, "all_histories", False):
        return list(HISTORY_MODES)
    if arguments.full_history:
        return ["full_history"]
    if arguments.flat_history:
        return ["flat_history"]
    return [DEFAULT_HISTORY_MODE]


def default_worker_count() -> int:
    """Number of parallel test processes. Input: none. Output: int
    (SLURM_CPUS_PER_TASK if set, else the machine's CPU count, capped at 32)."""
    available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    return max(1, min(32, available_cpus))


@dataclass
class ExperimentConfig:
    """Everything that can be changed for a run."""
    # --- model, data, output ---
    model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    prompt_style: str = "base"             # 'base' | 'style1' | 'style2' (base unless chosen)
    split: str = "dev"                     # 'dev' (90%) | 'eval' (held-out 10%)
    data_directory: str = "data"
    models_directory: str = "models"       # download_assets.py saves models to models/<model>/
    results_root: str = "results"          # results go to results/<model>/<history>/<style>/<split>/
    num_problems: int = 200
    seed: int = 0

    # --- generation ---
    max_new_tokens: int = 1024             # per model reply
    batch_size: int = 64                   # sequences per model.generate() call
    bon_batch_size: int = 160              # sequences per call when sampling best-of-N

    # --- best-of-N ---
    bon_n: int = 10                        # samples stored per problem (any N <= bon_n is analysed)
    bon_temperature: float = 0.8
    bon_top_p: float = 0.95

    # --- repair / reflection ---
    history_mode: str = DEFAULT_HISTORY_MODE   # 'latest' | 'full_history' | 'flat_history'
    max_rounds: int = 5                    # repair rounds after the single-shot attempt
    max_feedback_tests: int = 3            # failing tests described in one feedback message
    use_all_tests_feedback_level: str = "expected_vs_actual"

    # --- test execution ---
    n_workers: int = field(default_factory=default_worker_count)
    min_time_limit: float = 1.0            # seconds per test (EvalPlus default)
    time_limit_factor: float = 4.0         # per-test limit = max(min_time_limit, factor * reference time)
    max_timeouts_hidden: int = 3           # stop a hidden-test run after this many timeouts
    memory_limit_gb: float = 4.0           # per test process

    @property
    def results_directory(self) -> Path:
        """results/<model>/<history_mode>/<prompt_style>/<split>. Output: Path."""
        return (Path(self.results_root) / model_slug(self.model_name) / self.history_mode
                / self.prompt_style / self.split)
