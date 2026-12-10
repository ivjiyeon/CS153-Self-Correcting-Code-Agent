#!/bin/bash
#SBATCH --job-name=self_correcting_agent
#SBATCH --partition=gpu                 # <-- change to your cluster's GPU partition
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16              # test workers: the executor runs tests in parallel on these CPUs
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2                     # default: 1 style (base) x 3 history options x 1 shard = 3 tasks
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Runs ALL THREE history options (how earlier attempts are shown in reflection / repair rounds):
#   latest        one user message: initial prompt + Latest Code + method prompt   -> results/latest/...
#   full_history  the full multi-turn conversation (assistant turns) (--full-history) -> results/full_history/...
#   flat_history  one user message: initial prompt + Previous Code 1..n + method prompt
#                                                              (--flat-history)    -> results/flat_history/...
# Each array task runs ONE (prompt style, history option, shard) combination on its own GPU.
#
# Usage (run from the project folder):
#   python prepare_data.py              (once; creates data/raw, data/processed, data/private)
#   mkdir -p logs results
#
#   sbatch run_experiment.sbatch                                          # base style, all 3 histories
#   HISTORIES_TO_RUN="latest" sbatch --array=0-0 run_experiment.sbatch    # only the default (latest)
#   PROMPT_STYLES_TO_RUN="base style1" sbatch --array=0-5 run_experiment.sbatch   # 2 styles x 3 histories
#   NUM_SHARDS=4 sbatch --array=0-11 run_experiment.sbatch                # 3 histories x 4 shards
#
# Another model: download it on the login node into models/<model>/, then give its id (found there automatically):
#   python download_assets.py --model_name Qwen/Qwen2.5-7B-Instruct --skip_dataset
#   MODEL_NAME=Qwen/Qwen2.5-7B-Instruct sbatch run_experiment.sbatch
# Results go to results/<model>/<history>/<style>/<split>/, so different models never share a folder.
#
# The array range must be 0-(styles x histories x shards - 1). Task t = ((style * histories + history)
# * NUM_SHARDS + shard), so with the defaults: t=0 latest, t=1 full_history, t=2 flat_history.
# Every launch also writes results/<history>/<style>/<split>/run_metadata_shard<N>.jsonl (settings, versions).
# The analysis (analyze_results.py) needs NO GPU: run it on the login node after the jobs finish,
# e.g. `python analyze_results.py --all-histories` to compare the three options.

set -euo pipefail

# ---- Environment (edit for your cluster) ----
# module load cuda/12.1 python/3.10
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate coding_agent
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1                 # compute nodes are usually offline; run download_assets.py first
export TOKENIZERS_PARALLELISM=false

# ---- Experiment settings (each can be overridden from the shell when submitting) ----
MODEL_NAME="${MODEL_NAME:-/cluster/tufts/c26fa1cs0153/shared/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1}"
SPLIT="${SPLIT:-dev}"                   # "dev" (90%) for main runs; "eval" (held-out 10%) for the final run
NUM_PROBLEMS="${NUM_PROBLEMS:-200}"
USE_ALL_TESTS="${USE_ALL_TESTS:-0}"     # 1 = also run the extra use_all_tests condition
RESULTS_ROOT="${RESULTS_ROOT:-results}" # use e.g. results_pilot together with NUM_PROBLEMS=10 for a pilot
NUM_SHARDS="${NUM_SHARDS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"          # lower these two if a larger model runs out of GPU memory
BON_BATCH_SIZE="${BON_BATCH_SIZE:-160}"
PROMPT_STYLES_TO_RUN="${PROMPT_STYLES_TO_RUN:-base}"                              # space-separated: base style1 style2
HISTORIES_TO_RUN="${HISTORIES_TO_RUN:-latest full_history flat_history}"          # space-separated

read -r -a STYLE_LIST <<< "${PROMPT_STYLES_TO_RUN}"
read -r -a HISTORY_LIST <<< "${HISTORIES_TO_RUN}"
ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
NUM_COMBINATIONS=$(( ${#STYLE_LIST[@]} * ${#HISTORY_LIST[@]} * NUM_SHARDS ))
if [ "${ARRAY_TASK_ID}" -ge "${NUM_COMBINATIONS}" ]; then
    echo "ERROR: array task ${ARRAY_TASK_ID} is outside the grid: ${#STYLE_LIST[@]} style(s) x" \
         "${#HISTORY_LIST[@]} history option(s) x ${NUM_SHARDS} shard(s) = ${NUM_COMBINATIONS} tasks." \
         "Use --array=0-$(( NUM_COMBINATIONS - 1 ))." >&2
    exit 1
fi
SHARD_INDEX=$(( ARRAY_TASK_ID % NUM_SHARDS ))
STYLE_HISTORY_NUMBER=$(( ARRAY_TASK_ID / NUM_SHARDS ))
HISTORY_MODE="${HISTORY_LIST[$(( STYLE_HISTORY_NUMBER % ${#HISTORY_LIST[@]} ))]}"
PROMPT_STYLE="${STYLE_LIST[$(( STYLE_HISTORY_NUMBER / ${#HISTORY_LIST[@]} ))]}"

# translate the history option into the command-line flag of run_experiment.py
case "${HISTORY_MODE}" in
    latest)        HISTORY_FLAG="" ;;
    full_history)  HISTORY_FLAG="--full-history" ;;
    flat_history)  HISTORY_FLAG="--flat-history" ;;
    *) echo "ERROR: unknown history option '${HISTORY_MODE}' (use latest, full_history, flat_history)" >&2; exit 1 ;;
esac

EXTRA_FLAGS=""
if [ "${USE_ALL_TESTS}" = "1" ]; then EXTRA_FLAGS="--use_all_tests"; fi

cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
echo "Node: $(hostname) | style ${PROMPT_STYLE} | history ${HISTORY_MODE} | shard ${SHARD_INDEX}/${NUM_SHARDS} | split ${SPLIT} | CPUs ${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi || true

python run_experiment.py \
    --model_name "${MODEL_NAME}" \
    --prompt_style "${PROMPT_STYLE}" \
    --split "${SPLIT}" \
    --num_problems ${NUM_PROBLEMS} \
    --max_rounds 5 \
    --bon_n 10 \
    --batch_size ${BATCH_SIZE} \
    --bon_batch_size ${BON_BATCH_SIZE} \
    --shard_index ${SHARD_INDEX} \
    --num_shards ${NUM_SHARDS} \
    --data_directory data \
    --results_root "${RESULTS_ROOT}" \
    ${HISTORY_FLAG} \
    ${EXTRA_FLAGS}

echo "Finished style ${PROMPT_STYLE} history ${HISTORY_MODE} shard ${SHARD_INDEX}"
