"""One JSON line per attempt, stored per shard: results/<style>/<split>/<name>_shard<N>.jsonl.
An interrupted run resumes because finished attempts are found by (task, sample, round, level).

Record fields:
  prompt_style, split, method, task_id, sample, round, feedback_level, uses_hidden_feedback
  prompt_tokens, completion_tokens, gen_seconds           (cost)
  raw_output, thought, code                               (what the model wrote)
  visible_pass/total/all_pass/status/report               (visible tests; the report builds feedback)
  hidden_pass/total/all_pass/status/counts                (hidden tests: the score)
  standard_all_pass                                       (visible AND hidden: EvalPlus-style verdict)
  feedback_report, feedback_all_pass                      (use_all_tests only)
  gen_settings, timestamp"""
import glob
import json
import time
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

    def done_keys(self, name: str) -> set:
        """Attempts already stored. Input: name (str). Output: set of record keys."""
        return {record_key(record) for record in self.load(name)}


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
                code: str, evaluation: Dict[str, dict], round_index: int = 0, sample: int = 0,
                feedback_level: Optional[str] = None, thought: Optional[str] = None,
                gen_settings: Optional[dict] = None, uses_hidden_feedback: bool = False) -> dict:
    """Build the stored record of one attempt.

    Input:  config, method (str), problem, generation (Generation object), code (str) - sanitized code,
            evaluation ({"visible": report, "hidden": report}), round_index (int), sample (int),
            feedback_level (str or None), thought (str or None), gen_settings (dict),
            uses_hidden_feedback (bool).
    Output: dict (see module docstring).
    """
    visible, hidden = evaluation["visible"], evaluation["hidden"]
    return {
        "prompt_style": config.prompt_style, "split": config.split, "method": method,
        "task_id": problem.task_id, "sample": sample, "round": round_index,
        "feedback_level": feedback_level, "uses_hidden_feedback": uses_hidden_feedback,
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
