#!/bin/bash
# Train in the PyTorch image, then evaluate saved checkpoints in the vLLM image.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"

if [[ $# -lt 1 ]]; then
    echo "usage: $0 {full|projected|lora|grouped} --output-dir DIR [training options]" >&2
    exit 2
fi
kind=$1
shift
case "$kind" in
    full) training_script=scripts/run_full_finetune.py ;;
    projected) training_script=scripts/run_full_finetune_task_depth.py ;;
    lora) training_script=scripts/run_shared_lora.py ;;
    grouped) training_script=scripts/run_shared_lora_grouped_depth.py ;;
    *) echo "unknown training kind: $kind" >&2; exit 2 ;;
esac

run_dir=
previous=
for argument in "$@"; do
    if [[ "$previous" == --output-dir ]]; then
        run_dir=$argument
        previous=
        continue
    fi
    case "$argument" in
        --output-dir) previous=--output-dir ;;
        --output-dir=*) run_dir=${argument#--output-dir=} ;;
    esac
done
if [[ -z "$run_dir" ]]; then
    echo "--output-dir is required" >&2
    exit 2
fi

bash scripts/gpu_python.sh "$training_script" "$@"
python3 scripts/run_vllm_evaluations.py --run-dir "$run_dir"
