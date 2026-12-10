"""Checks that prompts and run settings are saved. Run: python -m pytest tests"""
import json
from dataclasses import dataclass

from src.config import ExperimentConfig
from src.data_loading import CodingProblem, TestSuite
from src.prompts import initial_messages
from src.records import ResultStore, make_record


@dataclass
class FakeGeneration:
    text: str = "```python\ndef minimum(a, b):\n    return min(a, b)\n```"
    prompt_tokens: int = 10
    completion_tokens: int = 5
    seconds: float = 0.1


def sample_problem() -> CodingProblem:
    suite = TestSuite(inputs=[[1, 2]], expected=[1], time_limits=[1.0])
    return CodingProblem("T/1", "Find the minimum.", "minimum", 0.0, ["assert minimum(1, 2) == 1"],
                         suite, suite, "")


def passing_report() -> dict:
    return {"n_total": 1, "n_pass": 1, "all_pass": True, "status": "pass", "counts": {"pass": 1}, "tests": []}


def test_record_contains_prompt_feedback_and_model(tmp_path):
    config = ExperimentConfig(prompt_style="style1", model_name="some/model")
    prompt = initial_messages(sample_problem(), "style1")
    record = make_record(config, "react", sample_problem(), FakeGeneration(), "code",
                         {"visible": passing_report(), "hidden": passing_report()}, prompt,
                         round_index=1, feedback_level="pass_fail", feedback_shown="Your solution failed 1 of 3 tests.")
    assert record["prompt_messages"] == prompt and record["model_name"] == "some/model"
    assert record["feedback_shown"].startswith("Your solution failed")
    store = ResultStore(tmp_path, shard_index=0)
    store.append("react_pass_fail", [record])
    assert store.load("react_pass_fail")[0]["prompt_messages"][0]["role"] == "system"


def test_run_metadata_is_appended_per_launch(tmp_path):
    config = ExperimentConfig(prompt_style="style2")
    store = ResultStore(tmp_path, shard_index=3)
    store.save_run_metadata(config, {"prompt_style": "style2"}, num_shards=4)
    path = store.save_run_metadata(config, {"prompt_style": "style2"}, num_shards=4)   # a resumed launch
    lines = [json.loads(line) for line in open(path)]
    assert path.name == "run_metadata_shard3.jsonl" and len(lines) == 2
    assert lines[0]["config"]["prompt_style"] == "style2" and lines[0]["num_shards"] == 4


def test_model_identity_matches_hub_id_and_cache_path():
    from src.records import model_identity
    cache_path = "/shared/hf_cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/abc123"
    assert model_identity(cache_path) == model_identity("Qwen/Qwen2.5-7B-Instruct") == "Qwen/Qwen2.5-7B-Instruct"
    assert model_identity("/local/my_model/") == "/local/my_model"


def test_results_of_another_model_are_refused(tmp_path):
    import pytest
    store = ResultStore(tmp_path, shard_index=0)
    record = make_record(ExperimentConfig(model_name="Qwen/Qwen2.5-3B-Instruct"), "single_shot", sample_problem(),
                         FakeGeneration(), "code", {"visible": passing_report(), "hidden": passing_report()}, [])
    store.append("single_shot", [record])
    store.save_run_metadata(ExperimentConfig(), {}, num_shards=1)          # metadata files are ignored by the check
    store.check_same_model("Qwen/Qwen2.5-3B-Instruct")                      # same model: fine
    store.check_same_model("/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/x")   # same model as a cache path: fine
    with pytest.raises(RuntimeError, match="different --results_root"):
        store.check_same_model("Qwen/Qwen2.5-7B-Instruct")
    ResultStore(tmp_path / "empty", shard_index=0).check_same_model("anything")    # empty folder: fine
