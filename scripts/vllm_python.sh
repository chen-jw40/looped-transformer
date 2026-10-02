#!/bin/bash
# Run isolated vLLM inference without changing the pinned training environment.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
module load apptainer/1.3.5
export PYTHONPATH="$repo_dir/.vllm-metrics:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export HF_MODULES_CACHE="$repo_dir/.hf_modules_vllm"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
# PBS exposes the single assigned GH200 as a UUID. vLLM 0.15.1's model
# inspection subprocess parses CUDA_VISIBLE_DEVICES as an integer, so remap
# that already-isolated device to the conventional local index.
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0
exec apptainer exec --nv \
    --bind "$repo_dir:$repo_dir" \
    --pwd "$repo_dir" \
    containers/nvidia-vllm-26.02-py3.sif \
    python3 "$@"
