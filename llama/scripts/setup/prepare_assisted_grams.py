#!/usr/bin/env python3
from __future__ import annotations

import sys
import subprocess
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from reforge_llama.setup.common import SetupError
from reforge_llama.setup.prepare_assisted_grams import main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (SetupError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
