"""Main RGB DMS loop with an optional clickable MLX90640 preview."""
from __future__ import annotations

import json
import logging
import sys
import tomllib
from pathlib import Path

import cv2

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from communication.safety_sender import SafetySender
from driver.driver_monitor import DEFAULT_CONFIG, DriverMonitor
from ui.camera_view import CameraViewSelector

CONFIG_PATH = PROJECT_ROOT / "config" / "drowsiness.toml"
LOGS_DIR = PROJECT_ROOT / "logs"
LATEST_STATE_PATH = LOGS_DIR / "latest_state.json"
WINDOW_NAME = "Occupant DMS - RGB / Thermal Selector"


def load_config() -> tuple[dict, dict, dict]:
    """Load driver, optional thermal display, and output configuration."""
    driver_cfg = DEFAULT_CONFIG.copy()
    thermal_cfg = {"enabled": False, "refresh_hz": 2, "poll_seconds": 0.5}
    output_cfg = {
        "enabled": False,
        "transport": "serial",
        "port": "/dev/serial0",
        "baudrate": 115200,
        "period_ms": 100,
    }
    try:
        with CONFIG_PATH.open("rb") as handle:
            raw = tomllib.load(handle)
        driver_cfg.update(raw.get("drowsiness", {}))
        driver_cfg.update(raw.get("vision", {}))
        thermal_cfg.update(raw.get("thermal", {}))
        output_cfg.update(raw.get("output", {}))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logging.warning("Using defaults (failed to read %s: %s)", CONFIG_PATH, exc)
    return driver_cfg, output_cfg, thermal_cfg


def write_latest_state(state_info: dict) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = LATEST_STATE_PATH.with_suffix(".tmp")
    try:
        tmp_path.write_text(json.dumps(state_info, indent=2), encoding="utf-8")
        tmp_path.replace(LATEST_STATE_PATH)
    except PermissionError:
        logging.warning("Could not update %s (permission denied)", LATEST_STATE_PATH)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(name)s: %(message)s")
    logger = logging.getLogger("DMSMain")
    driver_cfg, output_cfg, thermal_cfg = load_config()
    rgb_monitor = DriverMonitor(config=driver_cfg)
    camera_view = CameraViewSelector(
        refresh_hz=int(thermal_cfg.get("refresh_hz", 2)),
        poll_seconds=float(thermal_cfg.get("poll_seconds", 0.5)),
    )
    sender = SafetySender(output_cfg, logger=logger)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open RGB webcam (index 0).")
        sender.close()
        camera_view.close()
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, camera_view.on_mouse)
    logger.info("DMS ready. Click NORMAL RGB, THERMAL, or BOTH. Press Q to quit.")
    logger.info("RGB driver analysis remains active in all preview modes.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Failed to read frame from RGB camera.")
                break

            # Never switch off the RGB analysis: thermal is an optional display
            # channel only until a separately validated fusion model exists.
            annotated, driver_info = rgb_monitor.analyze(frame, draw=True)
            camera_view.update_eyewear(
                eyeglasses_probability=driver_info.get("eyeglasses_probability"),
                sunglasses_probability=driver_info.get("sunglasses_probability"),
            )
            driver_info.update(camera_view.status())
            sender.send(driver_info)
            write_latest_state(driver_info)

            cv2.imshow(WINDOW_NAME, camera_view.render(annotated))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        sender.close()
        camera_view.close()
        close = getattr(rgb_monitor, "close", None)
        if callable(close):
            close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    main()
