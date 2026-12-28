"""Run the thermal-camera branch without changing the RGB demo.

Set DMS_THERMAL_CAMERA_INDEX to the camera's OpenCV index. A trained thermal
ONNX checkpoint must be present at models/thermal_driver_v1.onnx for driver
states to be inferred. Without it, the preview runs but state is explicitly
reported as vision_unavailable; it never fabricates an alert/awake result.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal.driver_monitor import ThermalDriverMonitor, load_thermal_config
from thermal.frame import ThermalPreviewFrame
from thermal.opencv_source import OpenCVThermalSource


def to_display_image(pixels: np.ndarray) -> np.ndarray:
    """Create an 8-bit preview only; this conversion is not used for inference."""
    image = np.asarray(pixels)
    if image.dtype == np.uint8:
        return image.copy()
    return cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )


def main() -> int:
    config = load_thermal_config()
    camera_index = int(
        os.environ.get("DMS_THERMAL_CAMERA_INDEX", config.get("index", 0))
    )
    units = os.environ.get("DMS_THERMAL_UNITS", config.get("units", "grayscale"))

    try:
        source = OpenCVThermalSource(camera_index, units=units)
    except Exception as exc:
        print(f"[ThermalDemo] Camera error: {exc}")
        return 2

    monitor = ThermalDriverMonitor(config=config)
    if monitor.model is None:
        print("[ThermalDemo] Thermal camera preview is available.")
        print(f"[ThermalDemo] Inference disabled: {monitor.model_error}")
        print(
            "[ThermalDemo] Add a trained thermal ONNX model matching the "
            "documented 5-value output contract to enable driver-state inference."
        )

    print(f"[ThermalDemo] Camera index={camera_index}, units={units}")
    print("[ThermalDemo] Press Q to quit.")
    last_state = None

    try:
        while True:
            thermal_frame = source.read()
            if thermal_frame is None:
                print("[ThermalDemo] No frame received from camera.")
                break

            if isinstance(thermal_frame, ThermalPreviewFrame):
                # A color UVC feed may be a palette preview or a normal RGB
                # camera. It is display-only until the correct raw data path
                # or vendor SDK has been identified.
                color_preview = thermal_frame.pixels.copy()
                cv2.putText(
                    color_preview,
                    "PREVIEW ONLY - THERMAL INPUT NOT VERIFIED",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    color_preview,
                    "3-channel UVC image; raw mono/radiometric data required for inference",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("Thermal Driver Monitoring", color_preview)
                if last_state != "preview_only":
                    print(
                        "[ThermalDemo] Camera returns a 3/4-channel color image. "
                        "Showing preview only; no thermal inference is being run. "
                        "The feed may be colorized thermal or an RGB camera."
                    )
                    last_state = "preview_only"
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            _pixels, info = monitor.analyze(thermal_frame)
            preview = to_display_image(thermal_frame.pixels)
            color_preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
            state = info.get("state", "unknown")
            status = info.get("vision_status", "unknown")
            cv2.putText(
                color_preview,
                f"THERMAL DMS: {state.upper()}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if state == "alert" else (0, 0, 255),
                2,
            )
            cv2.putText(
                color_preview,
                f"Vision: {status}",
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.imshow("Thermal Driver Monitoring", color_preview)

            if state != last_state:
                print(
                    f"[ThermalDemo] state={state}, vision={status}, "
                    f"perclos={info.get('perclos')}, yaw={info.get('yaw')}, "
                    f"pitch={info.get('pitch')}"
                )
                last_state = state

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        source.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
