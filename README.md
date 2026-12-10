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
See the exact messages with `python -m src.prompts [--prompt_style base|style1|style2|all]
[--full-history | --flat-history | --all-histories] [--previous_attempts N]`.

## History options (reflection and repair rounds)
How earlier attempts are shown to the model. The method prompt (the review request, or the test feedback plus
"Fix the code") is worded the same in all three; only the packaging of the history differs.

| option | flag | what the model sees | results folder |
|---|---|---|---|
| `latest` (default) | none | system + **one** user message: initial prompt + `Latest Code` (repair: followed by its test feedback) + method prompt | `results/latest` |
| `flat_history` | `--flat-history` | system + **one** user message: initial prompt + `Previous Code 1..n` (repair: each followed by the test feedback on that code) + method prompt | `results/flat_history` |
| `full_history` | `--full-history` | the full multi-turn conversation: every attempt as an **assistant turn**, each followed by its method prompt | `results/full_history` |

`latest` and `flat_history` are the same single-message format (`latest` shows only the newest code) and show the
extracted code that was actually tested; only `full_history` uses assistant turns and shows the model's raw reply. Round 0 (single-shot, best-of-N) is the same in all options but is stored in each
option's own folder, so the three folders are independent and can be analysed or deleted separately.

## Run
```bash
pip install -r requirements.txt
python download_assets.py                    # login node: model + MBPP+
python prepare_data.py
python -m src.data_loading --split dev       # sanity: canonical passes, stub fails
# pilot (10 problems, separate folder so it never mixes with the real run):
python run_experiment.py --num_problems 10 --results_root results_pilot            # base style
python run_experiment.py --num_problems 10 --full-history --results_root results_pilot   # another history option
mkdir -p logs results && sbatch run_experiment.sbatch              # base style x ALL 3 history options (array 0-2)
HISTORIES_TO_RUN="latest" sbatch --array=0-0 run_experiment.sbatch  # only the default history
PROMPT_STYLES_TO_RUN="base style1" sbatch --array=0-5 run_experiment.sbatch   # 2 styles x 3 histories
python analyze_results.py --results_root results --split dev     # CPU only; default latest (--full-history / --flat-history)
python analyze_results.py --all-histories                        # all three + comparison against latest
```
Run `SPLIT="eval"` once at the end as a confirmation on the untouched 10%.

## Using a different model (e.g. Qwen2.5-7B)
The data from `prepare_data.py` does not depend on the model, so do not redo it.
1. **Pick the model.** The setup uses `Qwen/Qwen2.5-3B-Instruct`; the like-for-like larger model is
   `Qwen/Qwen2.5-7B-Instruct`. (`Qwen/Qwen2.5-Coder-7B-Instruct` changes the size *and* the code specialisation at once.)
2. **Download it on the login node** (internet needed; use the same cache folder as the existing model):
   `HF_HOME=/path/to/shared/hf_cache python download_assets.py --model_name Qwen/Qwen2.5-7B-Instruct --skip_dataset`
   and copy the `Model folder:` path it prints.
3. **Pilot on a GPU node** with its own results folder, and watch memory and time per problem:
   `python run_experiment.py --model_name <model folder> --num_problems 10 --results_root results_qwen7b_pilot`
4. **Full run**, again with its own results folder:
   `MODEL_NAME=<model folder> RESULTS_ROOT=results_qwen7b sbatch run_experiment.sbatch`
   If the GPU runs out of memory add `BATCH_SIZE=32 BON_BATCH_SIZE=80` (or lower); if jobs hit the time limit raise
   `#SBATCH --time` or use `NUM_SHARDS` (with a matching `--array`).
5. **Analyse** with a separate output folder, so the 3B tables are not overwritten:
   `python analyze_results.py --results_root results_qwen7b --all-histories --output_dir analysis_qwen7b`

Never reuse a results folder for another model: results are resumed by problem id, so the new model would skip
everything the old one finished. `run_experiment.py` refuses to start in a folder that holds another model's results
(each record stores its `model_name`; a Hugging Face id and a cache path of the same model count as the same model).
Qwen3 models need extra care: their chat template switches on a thinking mode by default, which this code does not
turn off yet.

## Results layout
`results/<latest|full_history|flat_history>/<base|style1|style2>/<split>/<name>_shard<N>.jsonl`, one line per attempt. Names: `single_shot`,
`reflection`, `best_of_n` (10 samples/problem), `react_<level>`, `react_use_all_tests`.
Each line holds everything about the attempt:
- **prompt**: `prompt_messages` (the exact chat sent to the model, as shaped by the history option) and, for repair
  rounds, `feedback_shown` (the feedback text the model saw)
- **output**: `raw_output`, `thought`, `code`
- **scores**: visible report (per-test detail), hidden counts, `standard_all_pass`
- **cost and setup**: tokens, seconds, `gen_settings`, `model_name`, `timestamp`

`run_metadata_shard<N>.jsonl` (same folder) gets one line per launch: full config, command-line
arguments, SLURM job ids, package versions and git commit. Hidden-test details (inputs/expected values) are
deliberately not stored, only pass counts, except in the `use_all_tests` condition.
Results written before this change have no `prompt_messages` and sit in `results/<style>/<split>`; they used the
full conversation, so move them to `results/full_history/<style>/<split>` and rename old `cot` / `react` style
folders to `style1` / `style2` (their `prompt_style` field still says the old name).

## Methods
- All methods start from the same greedy single-shot attempt; multi-round methods show earlier attempts according to the history option above.
- Repair and reflection stop when the visible tests pass (the reflecting model never sees this).
- Best-of-N: first of the first N samples passing the visible tests (else sample 0); any N <= 10 is analysed,
  and `matched_compute` compares each method with best-of-N at the smallest N costing at least as many tokens.
- `use_all_tests` hidden scores are no longer independent (flagged `uses hidden tests as feedback`).

## Analysis outputs (per style)
summary (hidden/visible/standard pass, overfit gap split into hard-coded vs other, repair rate, repeat rate,
tokens), paired comparisons (fixed / broken counts), matched-compute table, inspection list, and 3 plots.
