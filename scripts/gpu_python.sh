#!/bin/bash
# Run repository Python code inside the pinned CUDA container.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
module load apptainer/1.3.5
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export HF_MODULES_CACHE="$repo_dir/.hf_modules"
export PYTHONUNBUFFERED=1
exec apptainer exec --nv \
    --bind "$repo_dir:$repo_dir" \
    --pwd "$repo_dir" \
    containers/nvidia-pytorch-25.01-py3.sif \
    .venv-ouro-gpu/bin/python "$@"
