#!/usr/bin/env python3
"""Recommend an EAR threshold from labelled vision CSV captures.

CSV rows must use ``label=open`` and ``label=closed``.  Rows with unavailable
vision are ignored.  The recommendation lies midway between the 95th percentile
of closed-eye EAR and the 5th percentile of open-eye EAR, preserving margin on
both sides of the two distributions.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def values(paths: list[Path], label: str) -> list[float]:
    result: list[float] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                if row.get("label", "").lower() != label or row.get("vision_status") != "available":
                    continue
                try:
                    result.append(float(row["ear"]))
                except (KeyError, TypeError, ValueError):
                    pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", type=Path)
    args = parser.parse_args()
    opened, closed = values(args.csv, "open"), values(args.csv, "closed")
    if not opened or not closed:
        raise SystemExit("Need labelled label=open and label=closed rows with vision_status=available.")
    open_low = float(np.percentile(opened, 5))
    closed_high = float(np.percentile(closed, 95))
    threshold = (open_low + closed_high) / 2
    print(f"open EAR:   n={len(opened)}, p05={open_low:.3f}, median={np.median(opened):.3f}")
    print(f"closed EAR: n={len(closed)}, p95={closed_high:.3f}, median={np.median(closed):.3f}")
    print(f"Recommended drowsiness.ear_closed = {threshold:.3f}")
    if closed_high >= open_low:
        print("WARNING: distributions overlap; collect more representative data before changing the threshold.")


if __name__ == "__main__":
    main()
