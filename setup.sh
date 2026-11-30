#!/bin/bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source env.sh
mkdir -p logs runs assets "$HF_HOME"
if [[ ! -x .venv/bin/python ]]; then
    python -m venv --system-site-packages .venv
fi
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch, transformers, datasets; print("torch:", torch.__version__, "transformers:", transformers.__version__, "datasets:", datasets.__version__)'
python download_assets.py
