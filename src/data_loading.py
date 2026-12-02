"""Load the prepared MBPP+ splits from disk (created by prepare_data.py).

Folder layout:
  data/raw/        exact get_mbpp_plus() output (pickle) + manifest
  data/processed/  dev split (90%): model-facing problem text + visible tests
  data/private/    hidden tests for every problem, the held-out eval split (10%),
                   canonical solutions and the split manifest
Test inputs and expected outputs are pickled Python objects (tuples, dicts, sets and
complex numbers survive exactly), so no JSON deserialization is needed."""
import argparse
import json
import os
import pickle
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

DEFAULT_DATA_DIRECTORY = "data"
SPLIT_NAMES = ["dev", "eval"]


@dataclass
class TestSuite:
    """A list of test cases: call arguments, expected outputs and per-test time limits."""
    inputs: List[list]
    expected: List[Any]
    time_limits: List[float]               # seconds, max(1, 4 x reference time)


@dataclass
class CodingProblem:
    """One MBPP+ problem with its visible / hidden test split."""
    task_id: str                           # e.g. "Mbpp/100"
    description: str                       # natural-language task statement
    function_name: str                     # entry point the model must implement
    absolute_tolerance: float              # float tolerance used by the output comparison
    visible_tests: List[str]               # assert texts shown to the model
    visible: TestSuite                     # the cases behind visible_tests
    hidden: TestSuite                      # unseen cases (rest of base + MBPP+ extra inputs)
    reference_solution: str                # canonical code (sanity checks only)

    @property
    def task_number(self) -> int:
        """Numeric part of the task id. Output: int."""
        return int(self.task_id.split("/")[-1])


def render_test_text(function_name: str, argument_list: Sequence[Any], expected_output: Any,
                     max_length: int = 600) -> str:
    """Write a test case as an assert statement (shown in prompts).

    Input:  function_name (str), argument_list (sequence), expected_output (Any),
            max_length (int) - longer text is truncated.
    Output: str such as "assert add(2, 3) == 5".
    """
    argument_text = ", ".join(repr(argument) for argument in argument_list)
    test_text = f"assert {function_name}({argument_text}) == {expected_output!r}"
    return test_text if len(test_text) <= max_length else test_text[:max_length] + " ..."


def get_split_paths(data_directory: str, split_name: str) -> Dict[str, str]:
    """Locate the files of one split.

    Input:  data_directory (str), split_name (str) - 'dev' or 'eval'.
    Output: dict with keys problems, visible_suites, hidden_suites (file paths). The dev
            split's model-facing files are in processed/, the eval split lives entirely
            in private/. Hidden suites are always in private/.
    """
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"split_name must be one of {SPLIT_NAMES}")
    model_facing_folder = "processed" if split_name == "dev" else "private"
    return {
        "problems": os.path.join(data_directory, model_facing_folder, f"{split_name}_problems.jsonl"),
        "visible_suites": os.path.join(data_directory, model_facing_folder, f"{split_name}_visible_suites.pkl"),
        "hidden_suites": os.path.join(data_directory, "private", f"{split_name}_hidden_suites.pkl"),
    }


def load_problems(split_name: str, num_problems: int, seed: int, shard_index: int = 0,
                  num_shards: int = 1, data_directory: str = DEFAULT_DATA_DIRECTORY) -> List[CodingProblem]:
    """Load a split, sample reproducibly, and return this shard's slice.

    Input:  split_name (str), num_problems (int) - max problems to use, seed (int),
            shard_index / num_shards (int) - SLURM array sharding, data_directory (str).
    Output: List[CodingProblem] for this shard.
    """
    paths = get_split_paths(data_directory, split_name)
    with open(paths["problems"]) as problems_file:
        problem_records = [json.loads(line) for line in problems_file]
    with open(paths["visible_suites"], "rb") as visible_file:
        visible_suites = pickle.load(visible_file)
    with open(paths["hidden_suites"], "rb") as hidden_file:
        hidden_suites = pickle.load(hidden_file)
    with open(os.path.join(data_directory, "private", "canonical_solutions.pkl"), "rb") as solutions_file:
        canonical_solutions = pickle.load(solutions_file)

    random.Random(seed).shuffle(problem_records)
    selected_records = problem_records[:num_problems][shard_index::num_shards]
    return [CodingProblem(
        task_id=record["task_id"], description=record["description"],
        function_name=record["function_name"], absolute_tolerance=record["absolute_tolerance"],
        visible_tests=record["visible_tests"],
        visible=TestSuite(**visible_suites[record["task_id"]]),
        hidden=TestSuite(**hidden_suites[record["task_id"]]),
        reference_solution=canonical_solutions[record["task_id"]]) for record in selected_records]


if __name__ == "__main__":
    # Sanity check: canonical solutions must pass everything, a do-nothing stub must fail hidden tests.
    from src.config import ExperimentConfig
    from src.sandbox import evaluate_batch

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--split", default="dev", choices=SPLIT_NAMES)
    argument_parser.add_argument("--limit", type=int, default=10_000)
    argument_parser.add_argument("--data_directory", default=DEFAULT_DATA_DIRECTORY)
    parsed_arguments = argument_parser.parse_args()

    config = ExperimentConfig()
    problems = load_problems(parsed_arguments.split, parsed_arguments.limit, seed=0,
                             data_directory=parsed_arguments.data_directory)
    reference_results = evaluate_batch([(problem.reference_solution, problem) for problem in problems], config)
    stub_results = evaluate_batch(
        [(f"def {problem.function_name}(*arguments):\n    return None\n", problem) for problem in problems], config)
    issues = 0
    for problem, reference_result, stub_result in zip(problems, reference_results, stub_results):
        reference_ok = reference_result["visible"]["all_pass"] and reference_result["hidden"]["all_pass"]
        stub_fails = not stub_result["hidden"]["all_pass"]
        if not (reference_ok and stub_fails):
            issues += 1
            print(f"PROBLEM {problem.task_id}: reference_ok={reference_ok} stub_fails={stub_fails}")
    print(f"Checked {len(problems)} problems in split '{parsed_arguments.split}': {issues} with issues.")
