# Self-Correcting Coding Agent with Execution Feedback

Compares, on MBPP+ (loaded with `evalplus.data.get_mbpp_plus()`), with a small local Qwen model:
single-shot, self-reflection (no execution), best-of-N, and ReAct repair (up to 5 rounds) with three
feedback levels (`pass_fail`, `traceback`, `expected_vs_actual`), under three prompting styles
(`base`, `style1`, `style2`). **Only `base` runs unless another style is requested** with `--prompt_style`
(or `PROMPT_STYLES_TO_RUN` in the sbatch file). Optional extra condition `--use_all_tests`: feedback from visible AND hidden tests.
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

## Prompt styles
| style | reply format | previously |
|---|---|---|
| `base` (default) | one code block, nothing else | `base` |
| `style1` | think step by step, then end with one code block | `cot` |
| `style2` | `Thought:` then a code block; test results arrive as `Observation:` | `react` |

The *method* named `react` (repair with test feedback) is not a style and keeps its name.
See the exact messages with `python -m src.prompts [--prompt_style base|style1|style2|all] [--full_history]`.

## Run
```bash
pip install -r requirements.txt
python download_assets.py                    # login node: model + MBPP+
python prepare_data.py
python -m src.data_loading --split dev       # sanity: canonical passes, stub fails
# pilot (10 problems, separate folder so it never mixes with the real run):
python run_experiment.py --num_problems 10 --results_root results_pilot            # base style
mkdir -p logs results && sbatch run_experiment.sbatch                              # base only (default)
PROMPT_STYLES_TO_RUN="base style1 style2" sbatch --array=0-2 run_experiment.sbatch  # several styles
python analyze_results.py --results_root results --split dev     # CPU only, login node
```
Run `SPLIT="eval"` once at the end as a confirmation on the untouched 10%.

## Results layout
`results/<base|style1|style2>/<split>/<name>_shard<N>.jsonl`, one line per attempt. Names: `single_shot`,
`reflection`, `best_of_n` (10 samples/problem), `react_<level>`, `react_use_all_tests`.
Each line holds everything about the attempt:
- **prompt**: `prompt_messages` (the exact chat sent to the model, full history included) and, for repair
  rounds, `feedback_shown` (the feedback text the model saw)
- **output**: `raw_output`, `thought`, `code`
- **scores**: visible report (per-test detail), hidden counts, `standard_all_pass`
- **cost and setup**: tokens, seconds, `gen_settings`, `model_name`, `timestamp`

`run_metadata_shard<N>.jsonl` (same folder) gets one line per launch: full config, command-line
arguments, SLURM job ids, package versions and git commit. Hidden-test details (inputs/expected values) are
deliberately not stored, only pass counts, except in the `use_all_tests` condition.
Results written before this change have no `prompt_messages`; rename old `results/cot` and `results/react`
folders to `style1` and `style2` (their `prompt_style` field still says the old name).

## Methods
- All methods start from the same greedy single-shot attempt; multi-round methods keep the full conversation.
- Repair and reflection stop when the visible tests pass (the reflecting model never sees this).
- Best-of-N: first of the first N samples passing the visible tests (else sample 0); any N <= 10 is analysed,
  and `matched_compute` compares each method with best-of-N at the smallest N costing at least as many tokens.
- `use_all_tests` hidden scores are no longer independent (flagged `uses hidden tests as feedback`).

## Analysis outputs (per style)
summary (hidden/visible/standard pass, overfit gap split into hard-coded vs other, repair rate, repeat rate,
tokens), paired comparisons (fixed / broken counts), matched-compute table, inspection list, and 3 plots.
