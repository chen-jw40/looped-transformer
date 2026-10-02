#!/bin/bash
# Build a Python 3.12 venv on top of the CUDA-enabled PyTorch in the NGC image.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
module load apptainer/1.3.5

image=containers/nvidia-pytorch-25.01-py3.sif
test -f "$image"
(cd containers && sha256sum --check SHA256SUMS)

apptainer exec --bind "$repo_dir:$repo_dir" --pwd "$repo_dir" "$image" \
    python3 -m venv --system-site-packages .venv-ouro-gpu
apptainer exec --bind "$repo_dir:$repo_dir" --pwd "$repo_dir" "$image" \
    .venv-ouro-gpu/bin/python -m pip install --index-url https://pypi.org/simple --upgrade pip
apptainer exec --bind "$repo_dir:$repo_dir" --pwd "$repo_dir" "$image" \
    .venv-ouro-gpu/bin/python -m pip install --index-url https://pypi.org/simple -r requirements-ouro.txt
apptainer exec --bind "$repo_dir:$repo_dir" --pwd "$repo_dir" "$image" \
    .venv-ouro-gpu/bin/python -c \
    'import torch, transformers, peft; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__)'
