"""One JSON line per attempt, stored per shard: results/<style>/<split>/<name>_shard<N>.jsonl.
An interrupted run resumes because finished attempts are found by (task, sample, round, level).

Also written once per launch: results/<style>/<split>/run_metadata_shard<N>.jsonl (config, CLI
arguments, SLURM ids, package versions, git commit), so every result file can be traced to its settings.

Record fields:
  prompt_style, split, method, task_id, sample, round, feedback_level, uses_hidden_feedback
  model_name                                              (which model produced the attempt)
  prompt_messages                                         (the EXACT chat sent to the model: system +
                                                           user/assistant turns, ending with the new user message)
  feedback_shown                                          (repair only: the feedback text in that last message)
  prompt_tokens, completion_tokens, gen_seconds           (cost)
  raw_output, thought, code                               (what the model wrote)
  visible_pass/total/all_pass/status/report               (visible tests; the report builds feedback)
  hidden_pass/total/all_pass/status/counts                (hidden tests: the score)
  standard_all_pass                                       (visible AND hidden: EvalPlus-style verdict)
  feedback_report, feedback_all_pass                      (use_all_tests only)
  gen_settings, timestamp"""
import dataclasses
import glob
import re
import json
import os
import socket
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import ExperimentConfig
from src.data_loading import CodingProblem


def results_name(method: str, level: Optional[str] = None) -> str:
    """File name of a result set. Input: method (str), level (str or None). Output: str."""
    return method if level is None else f"{method}_{level}"


def record_key(record: dict) -> tuple:
    """Identity of an attempt. Input: record (dict). Output: tuple."""
    return (record["task_id"], record["sample"], record["round"], record["feedback_level"])


class ResultStore:
    """Reads and writes this shard's result files."""

    def __init__(self, results_directory: Path, shard_index: int):
        """Input: results_directory (Path), shard_index (int). Output: None."""
        self.results_directory = Path(results_directory)
        self.shard_index = shard_index

    def path(self, name: str) -> Path:
        """File of one result set. Input: name (str, e.g. 'single_shot'). Output: Path."""
        return self.results_directory / f"{name}_shard{self.shard_index}.jsonl"

    def append(self, name: str, records: List[dict]) -> None:
        """Append records. Input: name (str), records (List[dict]). Output: None."""
        file_path = self.path(name)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "a") as output_file:
            for record in records:
                output_file.write(json.dumps(record, default=str) + "\n")

    def load(self, name: str) -> List[dict]:
        """Read this shard's records. Input: name (str). Output: List[dict]."""
        file_path = self.path(name)
        if not file_path.exists():
            return []
        with open(file_path) as input_file:
            return [json.loads(line) for line in input_file if line.strip()]

    def check_same_model(self, model_name: str) -> None:
        """Refuse to continue in a results folder that holds another model's results. Attempts are
        resumed by problem / round only (the model is not part of the key), so reusing a folder for a
        new model would skip every problem and mix the results of the two models.

        Input:  model_name (str) - the model of this run. Output: None (raises RuntimeError on a mismatch;
                files written before records stored model_name are ignored).
        """
        for file_path in sorted(self.results_directory.glob(f"*_shard{self.shard_index}.jsonl")):
            if file_path.name.startswith("run_metadata"):
                continue
            with open(file_path) as input_file:
                first_line = next((line for line in input_file if line.strip()), None)
            stored_model = json.loads(first_line).get("model_name") if first_line else None
            if stored_model and model_identity(stored_model) != model_identity(model_name):
                raise RuntimeError(
                    f"{file_path} holds results of model '{stored_model}', but this run uses '{model_name}'. "
                    f"Results are resumed by problem id, so they would be skipped or mixed. "
                    f"Use a different --results_root for this model (e.g. results_{model_identity(model_name).split('/')[-1].lower()}).")

    def done_keys(self, name: str) -> set:
        """Attempts already stored. Input: name (str). Output: set of record keys."""
        return {record_key(record) for record in self.load(name)}

    def save_run_metadata(self, config: ExperimentConfig, command_line_arguments: Dict[str, Any],
                          num_shards: int) -> Path:
        """Append one line describing this launch to run_metadata_shard<N>.jsonl (a resumed run
        adds a second line, so the history of launches is kept).

        Input:  config (ExperimentConfig), command_line_arguments (dict, e.g. vars(args)),
                num_shards (int). Output: Path of the metadata file.
        """
        file_path = self.results_directory / f"run_metadata_shard{self.shard_index}.jsonl"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        run_metadata = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "shard_index": self.shard_index, "num_shards": num_shards,
            "config": dataclasses.asdict(config),
            "command_line_arguments": command_line_arguments,
            "hostname": socket.gethostname(),
            "slurm": {name: os.environ.get(name) for name in
                      ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST")},
            "package_versions": installed_package_versions(("torch", "transformers", "evalplus")),
            "git_commit": current_git_commit(),
        }
        with open(file_path, "a") as output_file:
            output_file.write(json.dumps(run_metadata, default=str) + "\n")
        return file_path


def model_identity(model_name: str) -> str:
    """Name that identifies a model whether it is given as a Hugging Face id or as a path into the
    Hugging Face cache (.../models--Qwen--Qwen2.5-7B-Instruct/snapshots/<hash>).

    Input:  model_name (str). Output: str, e.g. 'Qwen/Qwen2.5-7B-Instruct'.
    """
    cached = re.search(r"models--([^/\\]+)--([^/\\]+)", model_name)
    return f"{cached.group(1)}/{cached.group(2)}" if cached else model_name.rstrip("/\\")


def installed_package_versions(package_names) -> Dict[str, Optional[str]]:
    """Versions of installed packages. Input: package_names (iterable of str).
    Output: dict name -> version string (None if the package is not installed)."""
    versions = {}
    for package_name in package_names:
        try:
            versions[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            versions[package_name] = None
    return versions


def current_git_commit() -> Optional[str]:
    """Commit hash of the code that is running. Input: none.
    Output: str, or None if this is not a git checkout or git is unavailable."""
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                                   cwd=Path(__file__).resolve().parent)
        return completed.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_all_shards(results_directory: Path, name: str) -> List[dict]:
    """Read a result set from every shard (used by the analysis).

    Input:  results_directory (Path), name (str). Output: List[dict].
    """
    records = []
    for file_path in sorted(glob.glob(str(Path(results_directory) / f"{name}_shard*.jsonl"))):
        with open(file_path) as input_file:
            records.extend(json.loads(line) for line in input_file if line.strip())
    return records


def make_record(config: ExperimentConfig, method: str, problem: CodingProblem, generation: Any,
                code: str, evaluation: Dict[str, dict], prompt_messages: List[Dict[str, str]],
                round_index: int = 0, sample: int = 0, feedback_level: Optional[str] = None,
                thought: Optional[str] = None, gen_settings: Optional[dict] = None,
                uses_hidden_feedback: bool = False, feedback_shown: Optional[str] = None) -> dict:
    """Build the stored record of one attempt.

    Input:  config, method (str), problem, generation (Generation object), code (str) - sanitized code,
            evaluation ({"visible": report, "hidden": report}),
            prompt_messages (List[dict]) - the exact chat that was sent to the model,
            round_index (int), sample (int), feedback_level (str or None), thought (str or None),
            gen_settings (dict), uses_hidden_feedback (bool),
            feedback_shown (str or None) - the feedback text the model saw (repair rounds only).
    Output: dict (see module docstring).
    """
    visible, hidden = evaluation["visible"], evaluation["hidden"]
    return {
        "prompt_style": config.prompt_style, "split": config.split, "method": method,
        "task_id": problem.task_id, "sample": sample, "round": round_index,
        "feedback_level": feedback_level, "uses_hidden_feedback": uses_hidden_feedback,
        "model_name": config.model_name, "prompt_messages": prompt_messages, "feedback_shown": feedback_shown,
        "prompt_tokens": generation.prompt_tokens, "completion_tokens": generation.completion_tokens,
        "gen_seconds": round(generation.seconds, 3),
        "raw_output": generation.text, "thought": thought, "code": code,
        "visible_pass": visible["n_pass"], "visible_total": visible["n_total"],
        "visible_all_pass": visible["all_pass"], "visible_status": visible["status"], "visible_report": visible,
        "hidden_pass": hidden["n_pass"], "hidden_total": hidden["n_total"],
        "hidden_all_pass": hidden["all_pass"], "hidden_status": hidden["status"], "hidden_counts": hidden["counts"],
        "standard_all_pass": bool(visible["all_pass"] and hidden["all_pass"]),
        "gen_settings": gen_settings or {}, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def chunks(sequence: list, size: int) -> Iterator[list]:
    """Split a list into pieces. Input: sequence (list), size (int). Output: iterator of lists."""
    for start in range(0, len(sequence), size):
        yield sequence[start:start + size]
