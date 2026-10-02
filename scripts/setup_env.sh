#!/bin/bash
# Create the isolated environment used by the Ouro experiments.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"

if command -v module >/dev/null 2>&1; then
    module load python/3.11.15
fi

python3 -m venv .venv-ouro
. .venv-ouro/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt

python - <<'PY'
import torch
import transformers
import peft
import accelerate
import huggingface_hub

print(f"torch={torch.__version__}")
print(f"transformers={transformers.__version__}")
print(f"peft={peft.__version__}")
print(f"accelerate={accelerate.__version__}")
print(f"huggingface_hub={huggingface_hub.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"torch_cuda_runtime={torch.version.cuda}")
PY
