"""Single entry point for RGB or thermal driver monitoring.

Examples (PowerShell):
    $env:DMS_CAMERA_MODE = "rgb"
    python tools/run_dms.py

    $env:DMS_CAMERA_MODE = "thermal"
    $env:DMS_THERMAL_CAMERA_INDEX = "0"
    python tools/run_dms.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"


def main() -> int:
    mode = os.environ.get("DMS_CAMERA_MODE", "rgb").strip().lower()

    if mode == "rgb":
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        from src.demo_recorder import run_demo

        run_demo()
        return 0

    if mode == "thermal":
        if str(TOOLS) not in sys.path:
            sys.path.insert(0, str(TOOLS))
        from run_thermal_demo import main as run_thermal_demo

        return run_thermal_demo()

    print(
        f"Unsupported DMS_CAMERA_MODE={mode!r}. Choose 'rgb' or 'thermal'.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
