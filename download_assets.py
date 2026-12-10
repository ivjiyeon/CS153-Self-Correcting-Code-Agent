"""Download what the experiments need while the machine still has internet. Run this on the LOGIN node:
compute nodes are usually offline (run_experiment.sbatch sets HF_HUB_OFFLINE=1).

  1. the model (weights + tokenizer) into the Hugging Face cache ($HF_HOME/hub, or --cache_directory),
  2. the MBPP+ dataset into EvalPlus's cache (prepare_data.py reads it afterwards).

    python download_assets.py                                          # model from src/config.py + MBPP+
    python download_assets.py --model_name Qwen/Qwen2.5-7B-Instruct    # another model
    python download_assets.py --model_name Qwen/Qwen2.5-7B-Instruct --skip_dataset

It prints the model's local snapshot folder. Use that path (or the model id, if HF_HOME is the same on the
compute nodes) as `--model_name` of run_experiment.py, or as MODEL_NAME for sbatch."""
import argparse
import os
from pathlib import Path
from typing import List, Optional

from src.config import ExperimentConfig

SKIPPED_FILE_PATTERNS = ["*.bin", "*.pth", "*.onnx", "*.gguf", "*.h5", "original/*"]   # duplicates of the safetensors


def download_model(model_name: str, cache_directory: Optional[str]) -> str:
    """Download a model repository (skipping duplicate weight formats), or accept a local folder.

    Input:  model_name (str) - Hugging Face id like 'Qwen/Qwen2.5-7B-Instruct' or an existing local folder,
            cache_directory (str or None) - where to store it (None = the default Hugging Face cache).
    Output: str, the local folder that holds the model files.
    """
    if os.path.isdir(model_name):
        print(f"{model_name} is a local folder; nothing to download.")
        return model_name
    from huggingface_hub import snapshot_download
    print(f"Downloading {model_name} ...", flush=True)
    return snapshot_download(repo_id=model_name, cache_dir=cache_directory, ignore_patterns=SKIPPED_FILE_PATTERNS)


def verify_model_files(model_directory: str) -> List[str]:
    """Check that a model folder looks complete and that its tokenizer and chat template load
    (the weights themselves are NOT loaded, so this is safe on a login node).

    Input:  model_directory (str). Output: List[str] of problems found (empty = looks fine).
    """
    problems = []
    folder = Path(model_directory)
    if not (folder / "config.json").exists():
        problems.append("config.json is missing")
    if not list(folder.glob("*.safetensors")):
        problems.append("no *.safetensors weight files found")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_directory)
        tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    except Exception as error:      # any failure here means the model cannot be used for chat later
        problems.append(f"tokenizer / chat template could not be loaded: {error}")
    return problems


def download_dataset() -> int:
    """Fetch MBPP+ through EvalPlus (cached on disk by EvalPlus). Input: none.
    Output: int, number of problems."""
    from evalplus.data import get_mbpp_plus
    return len(get_mbpp_plus())


def main() -> None:
    """Download the model and/or dataset and print how to use them. Input: CLI args. Output: text on stdout."""
    parser = argparse.ArgumentParser(description="Download the model and MBPP+ (run on a node with internet).")
    parser.add_argument("--model_name", default=ExperimentConfig().model_name)
    parser.add_argument("--cache_directory", default=None,
                        help="Hugging Face cache folder (default: $HF_HOME/hub). Use a shared folder on a cluster.")
    parser.add_argument("--skip_model", action="store_true")
    parser.add_argument("--skip_dataset", action="store_true")
    arguments = parser.parse_args()

    if not arguments.skip_dataset:
        print(f"MBPP+ ready: {download_dataset()} problems")
    if not arguments.skip_model:
        model_directory = download_model(arguments.model_name, arguments.cache_directory)
        problems = verify_model_files(model_directory)
        for problem in problems:
            print(f"WARNING: {problem}")
        print(f"\nModel folder: {model_directory}")
        print("Use it with:")
        print(f"  python run_experiment.py --model_name {model_directory} ...")
        print(f"  MODEL_NAME={model_directory} RESULTS_ROOT=results_<model> sbatch run_experiment.sbatch")


if __name__ == "__main__":
    main()
