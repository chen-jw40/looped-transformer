"""Keep remote model test caches inside the writable project workspace."""
import os
from pathlib import Path

os.environ.setdefault('HF_MODULES_CACHE', str(Path(__file__).resolve().parents[1] / '.hf_modules'))
