"""Compatibility launcher for the canonical full DMS application.

New commands should use the repository-root entry point:

    python run_dms.py

This legacy path now delegates to that same entry point so the repository has
one supported full-application startup flow. Stand-alone thermal experiments
remain available through their dedicated tools/run_thermal_*.py scripts.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from run_dms import main as unified_main

    return unified_main()


if __name__ == "__main__":
    raise SystemExit(main())
