#!/bin/bash
# Download the processed data linked by the pinned TRACE README.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
mkdir -p data/downloads data/TRACE

archive=data/downloads/TRACE_data.zip
if [ ! -f "$archive" ]; then
    .venv-ouro/bin/python -m pip install gdown
    .venv-ouro/bin/gdown \
        'https://drive.google.com/file/d/1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV/view?usp=drive_link' \
        --output "$archive"
fi

python3 - "$archive" <<'PY'
import sys
import zipfile

archive = sys.argv[1]
if not zipfile.is_zipfile(archive):
    raise SystemExit(f"Downloaded file is not a ZIP archive: {archive}")
with zipfile.ZipFile(archive) as bundle:
    unsafe = [name for name in bundle.namelist() if name.startswith("/") or ".." in name.split("/")]
    if unsafe:
        raise SystemExit(f"Unsafe paths in archive: {unsafe[:5]}")
    bundle.extractall("data/TRACE")
PY

sha256sum "$archive"
find data/TRACE -type f -name '*.json' | sort
