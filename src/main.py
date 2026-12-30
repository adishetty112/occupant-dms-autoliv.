"""Main integration loop for the Occupant Detection & Driver Monitoring System."""

from __future__ import annotations

import json
import logging
import sys
import tomllib
from pathlib import Path

import cv2

# Ensure src/ is on the import path when run directly
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from communication.safety_sender import SafetySender
from driver.driver_monitor import DEFAULT_CONFIG, DriverMonitor\nfrom fusion.dual_camera_monitor import DualCameraMonitor\nfrom thermal.mlx90640_source import MLX90640Source

CONFIG_PATH = PROJECT_ROOT / "config" / "drowsiness.toml"
LOGS_DIR = PROJECT_ROOT / "logs"
LATEST_STATE_PATH = LOGS_DIR / "latest_state.json"


def load_config() -> tuple[dict, dict, dict]:
    """Load driver/vision config and output config from drowsiness.toml."""
    driver_cfg = DEFAULT_CONFIG.copy()
    thermal_cfg = {"enabled": False, "refresh_hz": 2, "poll_seconds": 0.5}\n    output_cfg = {
        "enabled": False,
        "transport": "serial",
        "port": "/dev/serial0",
        "baudrate": 115200,
        "period_ms": 100,
    }
    try:
        with CONFIG_PATH.open("rb") as f:
            raw = tomllib.load(f)
        driver_cfg.update(raw.get("drowsiness", {}))
        driver_cfg.update(raw.get("vision", {}))
        output_cfg.update(raw.get("output", {}))\n        thermal_cfg.update(raw.get("thermal", {}))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logging.warning("Using default config (failed to read %s: %s)", CONFIG_PATH, exc)
    return driver_cfg, output_cfg, thermal_cfg


def write_latest_state(state_info: dict) -> None:
    """Persist the latest driver state snapshot for debugging/demo UI."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = LATEST_STATE_PATH.with_suffix(".tmp")
    payload = json.dumps(state_info, indent=2)
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(LATEST_STATE_PATH)
    except PermissionError:
        # Windows may briefly lock latest_state.json (e.g. VS Code / antivirus); skip this frame.
        return


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("DMSMain")

    driver_cfg, output_cfg = load_config()
    monitor = DriverMonitor(config=driver_cfg)
    sender = SafetySender(output_cfg, logger=logger)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam (index 0).")
        sender.close()
        return

    logger.info("DMS running (serial_output=%s). Press Q in the video window to quit.", sender.enabled)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera.")
                break

            frame, driver_info = monitor.analyze(frame)
            sender.send(driver_info)
            write_latest_state(driver_info)

            cv2.imshow("Occupant DMS", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        sender.close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    main()