"""Checks for download_assets.py without internet. Run: python -m pytest tests"""
from download_assets import download_model, verify_model_files


def test_local_model_folder_is_used_without_downloading(tmp_path):
    assert download_model(str(tmp_path), models_directory="models") == str(tmp_path)


def test_incomplete_model_folder_is_reported(tmp_path):
    problems = verify_model_files(str(tmp_path))
    assert any("config.json" in problem for problem in problems)
    assert any("safetensors" in problem for problem in problems)


def test_complete_files_are_not_reported_as_missing(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"")
    problems = verify_model_files(str(tmp_path))
    assert not any("config.json" in problem or "safetensors" in problem for problem in problems)
