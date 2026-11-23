#!/bin/bash
# train.sbatch: train the 4 cross-validation folds (one per bone) for one k, one fold per V100.
#
#   sbatch train.sbatch                       # k = 5, folds 0-3
#   K=3 sbatch train.sbatch                   # k = 3
#   K=1 sbatch --array=2 train.sbatch         # (re)submit one fold
#
# Every job runs with --resume, so resubmitting a fold that hit the time limit continues
# from runs/k<K>/fold<N>/latest.pt (saved every 50 epochs).
#
# TODO(team): check --partition, --time, --mem and the environment setup against the
# cluster documentation before the first submission.

#SBATCH --job-name=unet25d
#SBATCH --array=0-3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_fold%a_%A.out
#SBATCH --error=logs/%x_fold%a_%A.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs runs

# Python 3.11, PyTorch 2.5.1 (CUDA 12.1 build). TODO(team): replace with the cluster setup.
# module load cuda/12.1
# source ~/unet_env/bin/activate

export UNET_DATA_ROOT="${UNET_DATA_ROOT:-/scratch/${USER}/capstone_data}"
K="${K:-5}"
FOLD="${SLURM_ARRAY_TASK_ID}"
echo "k=${K} fold=${FOLD} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}, data ${UNET_DATA_ROOT}"

python train.py \
    --plan plan.json \
    --fold "${FOLD}" \
    --k "${K}" \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --resume
