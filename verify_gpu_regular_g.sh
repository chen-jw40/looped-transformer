#!/bin/bash
#PBS -N verify_gpu
#PBS -q regular-g
#PBS -W group_list=gn77
#PBS -l select=1
#PBS -l walltime=00:10:00
#PBS -j oe

# Miyabi-G GPU availability check.
# Submit from the login node with: qsub verify_gpu_regular_g.sh

cd "${PBS_O_WORKDIR:-$PWD}" || exit 1

echo "=== PBS job ==="
echo "Job ID:     ${PBS_JOBID:-unknown}"
echo "Submit dir: ${PBS_O_WORKDIR:-unknown}"
echo "Host:       $(hostname)"
echo "Time:       $(date --iso-8601=seconds)"
echo "Node file:  ${PBS_NODEFILE:-unknown}"
if [ -n "${PBS_NODEFILE:-}" ] && [ -r "$PBS_NODEFILE" ]; then
    sort "$PBS_NODEFILE" | uniq -c
fi

echo
echo "=== CUDA environment ==="
if command -v module >/dev/null 2>&1; then
    module purge
    module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true
    module list 2>&1
fi

if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "nvcc: not found (this does not by itself mean the GPU is unavailable)"
fi

echo
echo "=== NVIDIA GPU ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi is not available on $(hostname)."
    exit 1
fi

nvidia-smi
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.free,compute_mode --format=csv

echo
echo "=== Optional PyTorch check ==="
if command -v python3 >/dev/null 2>&1; then
    python3 - <<'PY'
try:
    import torch
except ModuleNotFoundError:
    print("PyTorch is not installed in the active Python environment; skipped.")
else:
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available:  {torch.cuda.is_available()}")
    print(f"CUDA runtime:    {torch.version.cuda}")
    print(f"GPU count:       {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            print(f"GPU {index}:          {torch.cuda.get_device_name(index)}")
        value = torch.tensor([1.0], device="cuda") * 2
        print(f"CUDA tensor test: {value.item()}")
PY
else
    echo "python3: not found; PyTorch check skipped."
fi

echo
echo "GPU CHECK PASSED"
