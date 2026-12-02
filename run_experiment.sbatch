#!/bin/bash
#SBATCH --job-name=self_correcting_agent
#SBATCH --partition=gpu                 # <-- change to your cluster's GPU partition
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16              # test workers: the executor runs tests in parallel on these CPUs
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2                    # 3 prompt styles x 4 shards = 12 array tasks
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Before submitting:
#   python prepare_data.py              (once; creates data/raw, data/processed, data/private)
#   mkdir -p logs results
# The analysis (analyze_results.py) needs NO GPU: run it on the login node after the jobs finish.

set -euo pipefail

# ---- Environment (edit for your cluster) ----
# module load cuda/12.1 python/3.10
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate coding_agent
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1                 # compute nodes are usually offline; run download_assets.py first
export TOKENIZERS_PARALLELISM=false

# ---- Experiment settings ----
MODEL_NAME="/cluster/tufts/c26fa1cs0153/shared/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1" #"Qwen/Qwen2.5-Coder-3B-Instruct"
SPLIT="dev"                             # "dev" (90%) for main runs; "eval" (held-out 10%) for the final run
NUM_PROBLEMS=200
USE_ALL_TESTS=0                         # 1 = also run the extra use_all_tests condition
RESULTS_ROOT="results"                  # use e.g. results_pilot together with NUM_PROBLEMS=10 for a pilot
NUM_SHARDS=1
PROMPT_STYLES=(base cot react)          # results go to results/base, results/cot, results/react

PROMPT_STYLE=${PROMPT_STYLES[$(( SLURM_ARRAY_TASK_ID / NUM_SHARDS ))]}
SHARD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_SHARDS ))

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
