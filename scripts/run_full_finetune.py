#!/usr/bin/env python3
"""Train all Ouro weights sequentially without historical constraints."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.full_finetune_common import main


if __name__ == "__main__":
    main(projected=False)
