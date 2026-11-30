#!/bin/bash
# Source from setup and job scripts. Override JZ_TORCH_MODULE if necessary.
module purge || return 1
module load arch/h100 || return 1
module load "${JZ_TORCH_MODULE:-pytorch-gpu/py3/2.11.0}" || return 1
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
