#!/bin/bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs
[[ -x .venv/bin/python && -d assets/wikitext-103-raw-v1 && -d assets/qwen3-0.6b-base ]] || { echo 'Run bash setup.sh first.' >&2; exit 1; }
options=()
# Default account/partition/QoS come from Slurm, as in the supplied test.sh.
account="${JZ_ACCOUNT:-}"
# Also accept the positional account used by the earlier release.
if [[ $# -gt 0 && "$1" != -* ]]; then account="$1"; shift; fi
[[ -z "$account" ]] || options+=(--account="$account")
[[ -z "${JZ_PARTITION:-}" ]] || options+=(--partition="$JZ_PARTITION")
[[ -z "${JZ_QOS:-}" ]] || options+=(--qos="$JZ_QOS")
walltime=20:00:00
for arg in "$@"; do
    if [[ "$arg" == --smoke ]]; then
        walltime=00:20:00
        options+=(--job-name=onepass-smoke)
        break
    fi
done
options+=(--time="${JZ_TIME:-$walltime}")
sbatch "${options[@]}" train.slurm "$@"
