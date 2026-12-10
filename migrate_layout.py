"""Move results and analysis written in the OLD layout into per-model folders.

    old:  results/<history>/<style>/<split>/...        analysis/<history>/...   analysis/history_comparison_*.csv ...
    new:  results/<model>/<history>/<style>/<split>/...  analysis/<model>/<history>/...  analysis/<model>/history_comparison_*.csv

    python migrate_layout.py --dry_run                     # show what would move, change nothing
    python migrate_layout.py                               # move it
    python migrate_layout.py --model_name Qwen/Qwen2.5-3B-Instruct    # if the records do not name their model

<model> is the model's folder name (e.g. Qwen2.5-3B-Instruct), read from the `model_name` stored in the records.
Only old-layout items move (history folders, history_comparison_* files, and tables / plots named
..._<history>.csv|png); anything else you keep in results/ or analysis/ stays where it is. Nothing is overwritten."""
import argparse
import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from src.config import HISTORY_MODES, ExperimentConfig, model_slug


def detect_model_folder(results_root: Path) -> str:
    """Read the model's folder name from the records stored in the old layout.

    Input:  results_root (Path). Output: str, e.g. 'Qwen2.5-3B-Instruct'.
            Raises SystemExit if no record names a model, or if the records come from several models.
    """
    folders = set()
    for history in HISTORY_MODES:
        for file_path in sorted((results_root / history).glob("*/*/*_shard*.jsonl")):
            if file_path.name.startswith("run_metadata"):
                continue
            with open(file_path) as input_file:
                first_line = next((line for line in input_file if line.strip()), None)
            stored_model = json.loads(first_line).get("model_name") if first_line else None
            if stored_model:
                folders.add(model_slug(stored_model))
    if len(folders) == 1:
        return folders.pop()
    raise SystemExit(f"Cannot tell the model from the records (found: {sorted(folders) or 'none'}). Pass --model_name.")


def plan_moves(results_root: Path, analysis_root: Path, model_folder: str) -> List[Tuple[Path, Path]]:
    """List the (source, destination) pairs that bring the old layout into model_folder.

    Input:  results_root (Path), analysis_root (Path), model_folder (str). Output: List of (Path, Path).
    """
    moves = []
    for history in HISTORY_MODES:
        if (results_root / history).is_dir():
            moves.append((results_root / history, results_root / model_folder / history))
    if analysis_root.is_dir():
        for entry in sorted(analysis_root.iterdir()):
            old_history_folder = entry.is_dir() and entry.name in HISTORY_MODES
            old_table_or_plot = entry.is_file() and (
                entry.name.startswith("history_comparison_")
                or any(entry.stem.endswith(f"_{history}") for history in HISTORY_MODES) and entry.suffix in (".csv", ".png"))
            if old_history_folder or old_table_or_plot:
                moves.append((entry, analysis_root / model_folder / entry.name))
    return moves


def main() -> None:
    """Move the old-layout results and analysis into model folders. Input: CLI args. Output: moved files."""
    default = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Move old-layout results / analysis into per-model folders.")
    parser.add_argument("--results_root", default=default.results_root)
    parser.add_argument("--analysis_root", default="analysis")
    parser.add_argument("--model_name", default=None, help="id, path or folder name (default: read from the records)")
    parser.add_argument("--dry_run", action="store_true", help="only print what would be moved")
    arguments = parser.parse_args()

    results_root, analysis_root = Path(arguments.results_root), Path(arguments.analysis_root)
    if not plan_moves(results_root, analysis_root, "any"):
        print("Nothing to move: no old-layout folders found.")
        return
    model_folder = model_slug(arguments.model_name) if arguments.model_name else detect_model_folder(results_root)
    moves = plan_moves(results_root, analysis_root, model_folder)
    clashes = [destination for _, destination in moves if destination.exists()]
    if clashes:
        raise SystemExit(f"Refusing to overwrite: {[str(path) for path in clashes]}")
    print(f"model folder: {model_folder}")
    for source, destination in moves:
        print(f"{'would move' if arguments.dry_run else 'moving'}: {source} -> {destination}")
        if not arguments.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))


if __name__ == "__main__":
    main()
