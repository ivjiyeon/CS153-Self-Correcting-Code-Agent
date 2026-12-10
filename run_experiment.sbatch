#!/bin/bash
#SBATCH --job-name=self_correcting_agent
#SBATCH --partition=gpu                 # <-- change to your cluster's GPU partition
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16              # test workers: the executor runs tests in parallel on these CPUs
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-0                     # default: 1 style (base) x 1 shard = 1 array task (see "Usage")
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Usage (run from the project folder):
#   python prepare_data.py              (once; creates data/raw, data/processed, data/private)
#   mkdir -p logs results
#
#   sbatch run_experiment.sbatch                                  # base style only (default)
#   PROMPT_STYLES_TO_RUN="style1" sbatch run_experiment.sbatch    # one other style
#   PROMPT_STYLES_TO_RUN="base style1 style2" sbatch --array=0-2 run_experiment.sbatch
#
# Array task t runs style number (t / NUM_SHARDS) of PROMPT_STYLES_TO_RUN, shard (t % NUM_SHARDS).
# So the array range must be 0-(number_of_styles * NUM_SHARDS - 1); pass it with --array=... as above.
# Every launch also writes results/<style>/<split>/run_metadata_shard<N>.jsonl (settings, job ids, versions).
# The analysis (analyze_results.py) needs NO GPU: run it on the login node after the jobs finish.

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
PROMPT_STYLES_TO_RUN="${PROMPT_STYLES_TO_RUN:-base}"   # space-separated: base style1 style2 (default: base only)

read -r -a STYLE_LIST <<< "${PROMPT_STYLES_TO_RUN}"
ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
STYLE_NUMBER=$(( ARRAY_TASK_ID / NUM_SHARDS ))
if [ "${STYLE_NUMBER}" -ge "${#STYLE_LIST[@]}" ]; then
    echo "ERROR: array task ${ARRAY_TASK_ID} needs style number ${STYLE_NUMBER}, but PROMPT_STYLES_TO_RUN" \
         "has only ${#STYLE_LIST[@]} style(s) x ${NUM_SHARDS} shard(s). Fix --array." >&2
    exit 1
fi
PROMPT_STYLE="${STYLE_LIST[${STYLE_NUMBER}]}"
SHARD_INDEX=$(( ARRAY_TASK_ID % NUM_SHARDS ))

EXTRA_FLAGS=""
if [ "${USE_ALL_TESTS}" = "1" ]; then EXTRA_FLAGS="--use_all_tests"; fi

cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
echo "Node: $(hostname) | style ${PROMPT_STYLE} | shard ${SHARD_INDEX}/${NUM_SHARDS} | split ${SPLIT} | CPUs ${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi || true

python run_experiment.py \
    --model_name "${MODEL_NAME}" \
    --prompt_style "${PROMPT_STYLE}" \
    --split "${SPLIT}" \
    --num_problems ${NUM_PROBLEMS} \
    --max_rounds 5 \
    --bon_n 10 \
    --shard_index ${SHARD_INDEX} \
    --num_shards ${NUM_SHARDS} \
    --data_directory data \
    --results_root "${RESULTS_ROOT}" \
    ${EXTRA_FLAGS}

echo "Finished style ${PROMPT_STYLE} shard ${SHARD_INDEX}"
