#!/bin/bash
#SBATCH --job-name=onepass-sol
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="${JOBSCRATCH:-${TMPDIR:-/tmp}}"
echo "Job ${SLURM_JOB_ID:-unknown} | node $(hostname) | start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Avoid concurrent jobs writing the same checkpoint directory.
srun python -u train.py "$@"
