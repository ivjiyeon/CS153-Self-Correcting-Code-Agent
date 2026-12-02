# Self-Correcting Coding Agent with Execution Feedback

Compares, on MBPP+ (loaded with `evalplus.data.get_mbpp_plus()`), with a small local Qwen model:
single-shot, self-reflection (no execution), best-of-N, and ReAct repair (up to 5 rounds) with three
feedback levels (`pass_fail`, `traceback`, `expected_vs_actual`), each under three prompting styles
(`base`, `cot`, `react`). Optional extra condition `--use_all_tests`: feedback from visible AND hidden tests.
The executor, prompts, feedback, hard-coding detector and analysis are ported from the team notebook.

## Data (created by `python prepare_data.py`)
| folder | content |
|---|---|
| `data/raw/` | exact `get_mbpp_plus()` output + manifest |
| `data/processed/` | **dev split (90%)**: task text, 3 visible tests, visible suites |
| `data/private/` | hidden suites for all problems, **eval split (10%)**, canonical solutions, split manifest |

Visible = first 3 original MBPP inputs. Hidden = remaining original inputs + MBPP+ extra inputs
(minus duplicates). Per-test time limit = max(1 s, 4 x reference time). 5 problems with ambiguous
oracles (same list as the notebook) and a few others are excluded; reasons are in `split_manifest.json`.
Inputs/outputs are pickled Python objects, so no deserialization is needed.

## Run
```bash
pip install -r requirements.txt
python download_assets.py                    # login node: model + MBPP+
python prepare_data.py
python -m src.data_loading --split dev       # sanity: canonical passes, stub fails
# pilot (10 problems, separate folder so it never mixes with the real run):
python run_experiment.py --prompt_style react --num_problems 10 --results_root results_pilot
mkdir -p logs results && sbatch run_experiment.sbatch      # 3 styles x 4 shards
python analyze_results.py --results_root results --split dev     # CPU only, login node
```
Run `SPLIT="eval"` once at the end as a confirmation on the untouched 10%.

## Results layout
`results/<base|cot|react>/<split>/<name>_shard<N>.jsonl`, one line per attempt, including the raw
model output, thought, code and test reports. Names: `single_shot`, `reflection`,
`best_of_n` (10 samples/problem), `react_<level>`, `react_use_all_tests`.

## Methods
- All methods start from the same greedy single-shot attempt; multi-round methods keep the full conversation.
- Repair and reflection stop when the visible tests pass (the reflecting model never sees this).
- Best-of-N: first of the first N samples passing the visible tests (else sample 0); any N <= 10 is analysed,
  and `matched_compute` compares each method with best-of-N at the smallest N costing at least as many tokens.
- `use_all_tests` hidden scores are no longer independent (flagged `uses hidden tests as feedback`).

## Analysis outputs (per style)
summary (hidden/visible/standard pass, overfit gap split into hard-coded vs other, repair rate, repeat rate,
tokens), paired comparisons (fixed / broken counts), matched-compute table, inspection list, and 3 plots.
