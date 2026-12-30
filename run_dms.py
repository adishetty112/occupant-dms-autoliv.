"""Single entry point for the complete Occupant DMS application.

Run from the repository root:
    python run_dms.py

The full RGB DMS pipeline, occupant detection, rPPG, alerts, recording, and
clickable RGB / MLX90640 preview selector are started together by demo_recorder.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from demo_recorder import run_demo


def main() -> int:
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
