import json
import os
import tempfile
import time
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from telemetry.vehicle_speed import VehicleSpeedFileSource


class VehicleSpeedFileSourceTests(unittest.TestCase):
    def test_reads_fresh_numeric_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vehicle_speed.json"
            path.write_text(json.dumps({"speed_kmh": 52.5}), encoding="utf-8")
            source = VehicleSpeedFileSource(path, max_age_seconds=2.0)
            result = source.read()
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["speed_kmh"], 52.5)

    def test_missing_file_is_not_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = VehicleSpeedFileSource(Path(tmp) / "missing.json")
            self.assertEqual(source.read()["status"], "not_available")

    def test_stale_speed_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vehicle_speed.json"
            path.write_text(json.dumps({"speed_kmh": 70.0}), encoding="utf-8")
            old = time.time() - 10.0
            os.utime(path, (old, old))
            source = VehicleSpeedFileSource(path, max_age_seconds=1.0)
            result = source.read()
            self.assertEqual(result["status"], "stale")
            self.assertIsNone(result["speed_kmh"])

    def test_invalid_or_out_of_range_speed_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vehicle_speed.json"
            path.write_text(json.dumps({"speed_kmh": 999.0}), encoding="utf-8")
            source = VehicleSpeedFileSource(path, max_age_seconds=2.0)
            self.assertEqual(source.read()["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
