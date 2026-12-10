"""Checks for the per-model folders (results/<model>, analysis/<model>, models/<model>). Run: python -m pytest tests"""
import json
import sys
import types

import pytest

from analyze_results import find_model_folder
from download_assets import download_model
from migrate_layout import detect_model_folder, plan_moves
from src.config import ExperimentConfig, model_slug, resolve_model_path

CACHE_PATH = "/shared/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72"


def test_every_way_of_naming_a_model_gives_the_same_folder():
    names = ["Qwen/Qwen2.5-3B-Instruct", CACHE_PATH, "models/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", "/abs/models/Qwen2.5-3B-Instruct/"]
    assert {model_slug(name) for name in names} == {"Qwen2.5-3B-Instruct"}


def test_results_go_to_a_folder_per_model():
    config = ExperimentConfig(model_name=CACHE_PATH, history_mode="latest", prompt_style="base", split="dev")
    assert config.results_directory.parts[-5:] == ("results", "Qwen2.5-3B-Instruct", "latest", "base", "dev")


def test_model_is_loaded_from_the_models_folder_when_downloaded_there(tmp_path):
    models = tmp_path / "models"
    assert resolve_model_path("Qwen/Qwen2.5-7B-Instruct", str(models)) == "Qwen/Qwen2.5-7B-Instruct"   # not downloaded
    (models / "Qwen2.5-7B-Instruct").mkdir(parents=True)
    assert resolve_model_path("Qwen/Qwen2.5-7B-Instruct", str(models)) == str(models / "Qwen2.5-7B-Instruct")
    assert resolve_model_path(str(tmp_path), str(models)) == str(tmp_path)           # an existing folder is used as given


def test_download_goes_to_models_folder(tmp_path, monkeypatch):
    calls = {}
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda **kwargs: calls.update(kwargs) or kwargs["local_dir"]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    saved_in = download_model("Qwen/Qwen2.5-7B-Instruct", str(tmp_path / "models"))
    assert saved_in == str(tmp_path / "models" / "Qwen2.5-7B-Instruct")
    assert calls["repo_id"] == "Qwen/Qwen2.5-7B-Instruct" and calls["local_dir"] == saved_in


def make_old_layout(tmp_path, model_name="/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/x"):
    results, analysis = tmp_path / "results", tmp_path / "analysis"
    for history in ("latest", "flat_history"):
        folder = results / history / "base" / "dev"
        folder.mkdir(parents=True)
        (folder / "single_shot_shard0.jsonl").write_text(json.dumps({"model_name": model_name}) + "\n")
        (folder / "run_metadata_shard0.jsonl").write_text(json.dumps({"config": {}}) + "\n")
        (analysis / history).mkdir(parents=True)
    (analysis / "history_comparison_base_dev_flat_history.csv").write_text("x")
    (analysis / "summary_base_dev_latest.csv").write_text("x")
    (analysis / "notes.txt").write_text("keep me")
    (results / "view_results.py").write_text("keep me")
    return results, analysis


def test_migration_plan_moves_only_old_layout_items(tmp_path):
    results, analysis = make_old_layout(tmp_path)
    assert detect_model_folder(results) == "Qwen2.5-3B-Instruct"
    moved = {source.name: destination for source, destination in plan_moves(results, analysis, "Qwen2.5-3B-Instruct")}
    assert moved["latest"] in (results / "Qwen2.5-3B-Instruct" / "latest", analysis / "Qwen2.5-3B-Instruct" / "latest")
    assert moved["history_comparison_base_dev_flat_history.csv"] == analysis / "Qwen2.5-3B-Instruct" / "history_comparison_base_dev_flat_history.csv"
    assert "summary_base_dev_latest.csv" in moved
    assert "notes.txt" not in moved and "view_results.py" not in moved


def test_analysis_finds_the_model_folder(tmp_path):
    results_root = tmp_path / "results"
    (results_root / "Qwen2.5-3B-Instruct").mkdir(parents=True)
    assert find_model_folder(None, str(results_root)) == "Qwen2.5-3B-Instruct"                 # the only model
    assert find_model_folder("Qwen/Qwen2.5-7B-Instruct", str(results_root)) == "Qwen2.5-7B-Instruct"   # given explicitly
    (results_root / "Qwen2.5-7B-Instruct").mkdir()
    with pytest.raises(SystemExit, match="--model_name"):                                       # ambiguous
        find_model_folder(None, str(results_root))


def test_analysis_explains_the_old_layout(tmp_path):
    (tmp_path / "results" / "latest").mkdir(parents=True)
    with pytest.raises(SystemExit, match="migrate_layout.py"):
        find_model_folder(None, str(tmp_path / "results"))
