#!/bin/bash
# Fetch immutable model and TRACE source snapshots.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
. .venv-ouro/bin/activate

ouro_revision=574fa66cb8bf5abdc979642d01cf2b79b16bfab1
trace_revision=462e39f616134f4f819efeb3baea8638c03c7db4

mkdir -p models external

if [ ! -f models/Ouro-1.4B/config.json ]; then
    hf download ByteDance/Ouro-1.4B \
        --revision "$ouro_revision" \
        --local-dir models/Ouro-1.4B
fi

if [ ! -d external/TRACE/.git ]; then
    git clone https://github.com/BeyonderXX/TRACE.git external/TRACE
fi
git -C external/TRACE fetch origin "$trace_revision"
git -C external/TRACE checkout --detach "$trace_revision"

printf 'Ouro revision: %s\n' "$ouro_revision"
printf 'TRACE revision: %s\n' "$(git -C external/TRACE rev-parse HEAD)"

