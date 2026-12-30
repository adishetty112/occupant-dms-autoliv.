import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.driver_monitor import get_head_pose


class HeadPoseTests(unittest.TestCase):
    def _landmarks_for_yaw(self, yaw_degrees, width=640, height=480):
        model_points = np.asarray([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ], dtype=np.float64)
        camera_matrix = np.asarray([
            [float(width), 0.0, width / 2.0],
            [0.0, float(width), height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        rotation = np.radians([0.0, yaw_degrees, 0.0]).reshape(3, 1)
        translation = np.asarray([[0.0], [0.0], [1000.0]])
        points, _ = cv2.projectPoints(
            model_points, rotation, translation, camera_matrix, np.zeros((4, 1))
        )
        points = points.reshape(-1, 2)

        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
        indices = [1, 152, 33, 263, 61, 291]
        for index, (x, y) in zip(indices, points):
            landmarks[index] = SimpleNamespace(x=x / width, y=y / height)
        return landmarks

    def test_frontal_face_has_near_zero_yaw(self):
        pose = get_head_pose(self._landmarks_for_yaw(0.0), 640, 480)
        self.assertIsNotNone(pose[1])
        self.assertAlmostEqual(pose[1], 0.0, delta=1.0)

    def test_turning_head_changes_yaw(self):
        pose = get_head_pose(self._landmarks_for_yaw(25.0), 640, 480)
        self.assertIsNotNone(pose[1])
        self.assertAlmostEqual(abs(pose[1]), 25.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
