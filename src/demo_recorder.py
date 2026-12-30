import cv2
import os
import time
import numpy as np
from datetime import datetime
from pathlib import Path

from occupant.occupant_detector import OccupantDetector
from driver.driver_monitor      import DriverMonitor
from vitals.rppg                import RPPGMonitor
from alerts.alert_engine        import AlertEngine
from thermal.mlx90640_source import MLX90640Source

# --- Config ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = str(PROJECT_ROOT / "demo")
WINDOW_NAME = "Autoliv DMS - Live Demo"

# Camera 1 reported 1280x720 on this setup and is likely the Camo virtual camera.
# Override without editing code, e.g. PowerShell: $env:DMS_CAMERA_INDEX = "0"
CAMERA_INDEX = int(os.environ.get("DMS_CAMERA_INDEX", "1"))
CAMERA_BACKEND = os.environ.get("DMS_CAMERA_BACKEND", "AUTO").upper()
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FPS = 30
RECORD = True   # set False to just view without saving

# Camera selector state. The RGB DMS pipeline remains active in every view mode.
CAMERA_VIEW = {"mode": "rgb", "thermal_source": None, "thermal_attempted": False,
               "thermal_error": None, "thermal_frame": None, "last_thermal_read": 0.0}
THERMAL_POLL_SECONDS = 0.5


def _camera_view_click(event, x, y, flags, userdata):
    """Switch the live preview using the on-screen RGB / Thermal / Both buttons."""
    if event != cv2.EVENT_LBUTTONDOWN or y < 52 or y > 104:
        return
    modes = [("rgb", 12, 142), ("thermal", 154, 302), ("both", 314, 442)]
    for mode, left, right in modes:
        if left <= x <= right:
            CAMERA_VIEW["mode"] = mode
            if mode != "rgb" and CAMERA_VIEW["thermal_source"] is None:
                CAMERA_VIEW["thermal_attempted"] = False
            return


def _draw_camera_selector(frame):
    """Draw clickable mode controls in the DMS preview window."""
    labels = [("rgb", "NORMAL RGB"), ("thermal", "THERMAL"), ("both", "BOTH")]
    bounds = [(12, 142), (154, 302), (314, 442)]
    y1, y2 = 58, 98
    for (mode, label), (x1, x2) in zip(labels, bounds):
        active = CAMERA_VIEW["mode"] == mode
        fill = (35, 105, 55) if active else (45, 45, 55)
        cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), C_GREEN if active else C_GRAY, 2)
        cv2.putText(frame, label, (x1 + 10, y1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_WHITE, 1, cv2.LINE_AA)
    return frame


def _thermal_preview(thermal_frame, width, height, error=None):
    """Render the raw 24x32 temperature array as a display-only heat map."""
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    if thermal_frame is None:
        message = error or "THERMAL SENSOR NOT CONNECTED"
        cv2.putText(panel, message[:58], (24, max(42, height // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_ORANGE, 2, cv2.LINE_AA)
        cv2.putText(panel, "MLX90640 status: unavailable", (24, max(76, height // 2 + 34)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_WHITE, 1, cv2.LINE_AA)
        return panel
    low = float(np.min(thermal_frame))
    high = float(np.max(thermal_frame))
    span = max(high - low, 0.1)
    normalized = np.clip((thermal_frame - low) * (255.0 / span), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    panel = cv2.resize(colored, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.putText(panel, f"THERMAL ARRAY  |  MIN {low:.1f} C  MAX {high:.1f} C",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 2, cv2.LINE_AA)
    cv2.putText(panel, "32 x 24 raw temperature map - not facial/drowsiness detection",
                (16, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_WHITE, 1, cv2.LINE_AA)
    return panel


def _update_thermal_input():
    """Initialize/read MLX90640 only when the user selects a thermal view."""
    if CAMERA_VIEW["mode"] == "rgb":
        return
    if not CAMERA_VIEW["thermal_attempted"]:
        CAMERA_VIEW["thermal_attempted"] = True
        try:
            CAMERA_VIEW["thermal_source"] = MLX90640Source(refresh_hz=2)
            CAMERA_VIEW["thermal_error"] = None
            print("[Demo] MLX90640 thermal sensor connected.")
        except Exception as exc:
            CAMERA_VIEW["thermal_source"] = None
            CAMERA_VIEW["thermal_error"] = str(exc)
            print(f"[Demo] Thermal sensor unavailable: {exc}")
    source = CAMERA_VIEW["thermal_source"]
    now = time.monotonic()
    if source is not None and now - CAMERA_VIEW["last_thermal_read"] >= THERMAL_POLL_SECONDS:
        try:
            CAMERA_VIEW["thermal_frame"] = source.read()
            CAMERA_VIEW["thermal_error"] = None
            CAMERA_VIEW["last_thermal_read"] = now
        except Exception as exc:
            CAMERA_VIEW["thermal_frame"] = None
            CAMERA_VIEW["thermal_error"] = str(exc)
            print(f"[Demo] Thermal read failed: {exc}")

# --- Colors ---
C_GREEN  = (0, 255, 140)
C_ORANGE = (0, 165, 255)
C_RED    = (0, 0, 255)
C_BLUE   = (255, 200, 0)
C_WHITE  = (255, 255, 255)
C_GRAY   = (150, 150, 150)
C_BLACK  = (0, 0, 0)

STATE_COLORS = {
    "alert":              C_GREEN,
    "drowsy":             C_ORANGE,
    "sleeping":           C_RED,
    "distracted":         (0, 220, 255),
    "phone_use":          C_RED,
    "face_detected":      (255, 255, 0),
    "calibrating":         C_ORANGE,
    "vision_unavailable": C_RED,
    "no_face":            C_GRAY,
    "unknown":            C_GRAY,
}

def is_black_camera_frame(frame):
    """Detect a stuck/empty virtual-camera image, not merely a dim scene."""
    mean_intensity = float(np.mean(frame))
    frame_variation = float(np.std(frame))
    return mean_intensity < 1.0 and frame_variation < 1.5


def draw_camera_warning(frame, message):
    """Show camera-input faults without hiding the whole video."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    box_w = min(w - 40, 820)
    box_h = 92
    x1 = max(20, (w - box_w) // 2)
    y1 = max(20, (h - box_h) // 2)
    cv2.rectangle(overlay, (x1, y1), (x1 + box_w, y1 + box_h), (0, 0, 120), -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
    cv2.putText(frame, message, (x1 + 20, y1 + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, "Check Camo Studio: camera active, preview visible, phone connected.",
                (x1 + 20, y1 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                C_WHITE, 1, cv2.LINE_AA)
    return frame

def open_camera_feed():
    """Open the selected camera and accept only a backend returning real frames."""
    backends = {"MSMF": cv2.CAP_MSMF, "DSHOW": cv2.CAP_DSHOW}
    if CAMERA_BACKEND == "AUTO":
        candidates = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
    elif CAMERA_BACKEND in backends:
        candidates = [(CAMERA_BACKEND, backends[CAMERA_BACKEND])]
    else:
        raise ValueError("DMS_CAMERA_BACKEND must be AUTO, MSMF, or DSHOW")

    for backend_name, backend in candidates:
        print(f"[Demo] Trying camera {CAMERA_INDEX} with {backend_name}...")
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if not cap.isOpened():
            print(f"[Demo] {backend_name}: could not open camera index {CAMERA_INDEX}")
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # A virtual-camera driver can report isOpened=True while returning
        # all-zero frames. Validate pixels before starting the DMS.
        for attempt in range(30):
            ok, sample = cap.read()
            if ok and sample is not None and sample.size:
                mean_intensity = float(np.mean(sample))
                frame_variation = float(np.std(sample))
                if not is_black_camera_frame(sample):
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    reported_fps = cap.get(cv2.CAP_PROP_FPS)
                    actual_fps = reported_fps if 1 <= reported_fps <= 120 else float(FPS)
                    print(
                        f"[Demo] Camera {CAMERA_INDEX} active via {backend_name}: "
                        f"{width}x{height} @ {actual_fps:.1f} FPS; "
                        f"frame mean={mean_intensity:.2f}, std={frame_variation:.2f}"
                    )
                    return cap, sample, width, height, actual_fps, backend_name
            if attempt in (9, 19):
                print(f"[Demo] {backend_name}: waiting for a non-black frame...")

        print(f"[Demo] {backend_name}: opened, but returned only blank/black frames.")
        cap.release()

    print(
        f"[Error] No usable video frames from camera {CAMERA_INDEX}. "
        "Confirm the phone preview is live in Camo Studio and that the Camo "
        "virtual-camera compatibility component is installed."
    )
    return None, None, 0, 0, float(FPS), None


def draw_hud(frame, driver_info, vitals_info, seat_map, alerts, elapsed):
    h, w = frame.shape[:2]

    # --- Semi-transparent top bar ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Title
    cv2.putText(frame, "AUTOLIV - Occupant Detection & Driver Monitoring System",
                (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_BLUE, 1)
    cv2.putText(frame, f"NMAM Institute of Technology  |  {datetime.now().strftime('%H:%M:%S')}  |  REC {int(elapsed)}s",
                (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1)

    # --- Red recording dot ---
    cv2.circle(frame, (w - 24, 20), 7, C_RED, -1)
    cv2.putText(frame, "REC", (w - 50, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_RED, 1)

    # --- Semi-transparent bottom panel ---
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 160), (w, h), (10, 10, 20), -1)
    cv2.addWeighted(overlay2, 0.78, frame, 0.22, 0, frame)

    # --- Driver state box ---
    state       = driver_info.get("state", "unknown")
    state_color = STATE_COLORS.get(state, C_GRAY)
    ear_value      = driver_info.get("ear")
    perclos_value  = driver_info.get("perclos")
    ear            = float(ear_value) if ear_value is not None else 0.0
    perclos        = float(perclos_value) if perclos_value is not None else 0.0
    ear_display    = f"{ear:.3f}" if ear_value is not None else "N/A"
    perclos_display = f"{perclos:.3f}" if perclos_value is not None else "N/A"
    yaw            = driver_info.get("yaw") or 0

    # Left column - driver state
    cv2.putText(frame, "DRIVER STATE",
                (12, h - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1)
    cv2.putText(frame, state.upper(),
                (12, h - 118), cv2.FONT_HERSHEY_SIMPLEX, 0.85, state_color, 2)
    ratio_limit = float(driver_info.get("drowsy_threshold", 0.20))
    ratio_text = (
        f"{perclos * 100:.1f}% / {ratio_limit * 100:.0f}% limit"
        if perclos_value is not None else "collecting valid eye samples"
    )
    ratio_window = float(driver_info.get("drowsy_window_seconds", 10.0))
    cv2.putText(frame, f"EAR: {ear_display}   {ratio_window:g}s CLOSED-EYE RATIO: {ratio_text}",
                (12, h - 94), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_WHITE, 1)
    # FaceAttribNet separates dark sunglasses from clear lenses and bare eyes.
    vision_status = driver_info.get("vision_status", "unavailable")
    eyes_reliable = driver_info.get("eyes_reliable", False)
    sunglasses_probability = driver_info.get("sunglasses_probability")
    eyeglasses_probability = driver_info.get("eyeglasses_probability")

    if state == "no_face":
        eye_label, eye_color = "NO FACE", C_GRAY
    elif vision_status == "occluded":
        eye_label, eye_color = "SUNGLASSES DETECTED", C_RED
    elif vision_status == "model_missing":
        eye_label, eye_color = "MODEL MISSING - RUN DOWNLOAD", C_RED
    elif vision_status == "model_error":
        eye_label, eye_color = "MODEL ERROR - CHECK INSTALL", C_RED
    elif eyes_reliable and vision_status == "available":
        if eyeglasses_probability is not None and eyeglasses_probability >= 0.5:
            eye_label, eye_color = "EYES VISIBLE (CLEAR GLASSES)", C_GREEN
        else:
            eye_label, eye_color = "EYES VISIBLE", C_GREEN
    else:
        eye_label, eye_color = "CHECKING EYE VISIBILITY", C_ORANGE

    confidence_text = (
        f"  Sunglasses: {float(sunglasses_probability):.2f}"
        if sunglasses_probability is not None else ""
    )
    left_eye_probability = driver_info.get("left_eye_open_probability")
    right_eye_probability = driver_info.get("right_eye_open_probability")
    eye_scores_text = (
        f"  Open L/R: {float(left_eye_probability):.2f}/{float(right_eye_probability):.2f}"
        if left_eye_probability is not None and right_eye_probability is not None
        else ""
    )
    cv2.putText(frame, f"Eyes: {eye_label}{confidence_text}{eye_scores_text}",
                (12, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.40, eye_color, 1)

    yaw_value = driver_info.get("yaw")
    pose_ready = driver_info.get("head_pose_calibrated", False)
    yaw_text = f"{float(yaw_value):.1f} deg" if yaw_value is not None else "N/A"
    pose_text = "READY" if pose_ready else "CALIBRATING - FACE FORWARD"
    closed_seconds = float(driver_info.get("eyes_closed_seconds", 0.0))
    sleep_limit = float(driver_info.get("sleeping_threshold_seconds", 3.0))
    eye_state = str(driver_info.get("eye_state", "uncertain")).upper()
    sleep_color = C_RED if driver_info.get("state") == "sleeping" else (
        C_ORANGE if eye_state == "CLOSED" else C_GREEN
    )
    cv2.putText(
        frame,
        f"EYE STATE: {eye_state}   SLEEP TIMER: {closed_seconds:.1f}/{sleep_limit:.1f}s",
        (12, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, sleep_color, 1,
    )

    # Middle column - vitals
    bpm     = vitals_info.get("bpm") or 0
    breath  = vitals_info.get("breathing_rate") or 0
    stress  = vitals_info.get("stress", "unknown")
    quality = vitals_info.get("signal_quality", "collecting")

    stress_color = C_GREEN if stress in ["normal", "low"] else C_ORANGE if stress == "elevated" else C_RED

    mid = w // 3
    cv2.putText(frame, "VITAL SIGNS",
                (mid, h - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1)
    cv2.putText(frame, f"{bpm} BPM" if bpm > 0 else "Collecting...",
                (mid, h - 118), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                C_BLUE if bpm > 0 else C_GRAY, 2)
    cv2.putText(frame, f"Breathing : {breath} /min",
                (mid, h - 94), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_WHITE, 1)
    cv2.putText(frame, f"BPM band  : {stress.upper()} (proxy)",
                (mid, h - 74), cv2.FONT_HERSHEY_SIMPLEX, 0.42, stress_color, 1)
    cv2.putText(frame, f"Signal    : {quality}",
                (mid, h - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_WHITE, 1)

    # Right column - occupants
    occupied   = seat_map.get("total_occupied", 0)
    detections = seat_map.get("detections", [])

    right = (2 * w) // 3
    cv2.putText(frame, "VISIBLE OCCUPANTS",
                (right, h - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1)
    people = seat_map.get("persons_detected", 0)
    pets = seat_map.get("pets_detected", 0)
    cv2.putText(frame, f"{people} PEOPLE  |  {pets} PETS",
                (right, h - 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, C_ORANGE, 2)
    for i, det in enumerate(detections[:2]):
        cv2.putText(
            frame,
            f"{det['label'].upper()}: {int(det['confidence'] * 100)}%",
            (right, h - 94 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_WHITE, 1,
        )

    # --- Alert banner ---
    if alerts:
        latest = alerts[0]
        level  = latest.get("level", "WARNING")
        msg    = latest.get("message", "")
        color  = (0, 0, 200) if level == "CRITICAL" else (0, 130, 200)
        cv2.rectangle(frame, (0, 52), (w, 90), color, -1)
        cv2.putText(frame, f"  [{level}]  {msg}",
                    (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58, C_WHITE, 2)

    # --- PERCLOS bar (bottom-left strip, no overlap) ---
    bar_x = 12
    bar_y = h - 18
    bar_h = 8
    bar_full_w = max(w // 3 - 68, 80)
    bar_w = int(bar_full_w * min(float(perclos), 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_full_w, bar_y + bar_h), (40, 40, 40), -1)
    bar_color = C_RED if perclos > 0.8 else C_ORANGE if perclos > 0.5 else C_GREEN
    if bar_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), bar_color, -1)
    cv2.putText(frame, f"{int(perclos*100)}%",
                (bar_x + bar_full_w + 6, bar_y + bar_h),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, bar_color, 1)

    return frame


def run_demo():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    print("[Demo] Initializing modules...")
    occupant_detector = OccupantDetector()
    driver_monitor    = DriverMonitor()
    rppg_monitor      = RPPGMonitor()
    alert_engine      = AlertEngine()

    cap, first_frame, fw, fh, recording_fps, backend_name = open_camera_feed()
    if cap is None:
        return

    if fw < 1280 or fh < 720:
        print("[Warning] Camera delivered less than 720p. Check Camo Studio resolution and lens.")
    if fw < 1280 or fh < 720:
        print("[Warning] Camera delivered less than 720p. Check Camo Studio resolution and lens.")

    # Full-screen resizable window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW_NAME, _camera_view_click)

    # Video writer
    writer = None
    if RECORD:
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"{OUTPUT_DIR}/autoliv_demo_{ts}.mp4"
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, recording_fps, (fw, fh))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create demo recording: {out_path}")
        print(f"[Demo] Recording {fw}x{fh} @ {recording_fps:.1f} FPS to {out_path}")

    print("[Demo] Running - press Q to stop")
    start = time.time()
    alerts = []
    frame_number = 0
    black_frame_count = 0
    first_frame_stats_logged = False

    pending_frame = first_frame
    while True:
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ret = True
        else:
            ret, frame = cap.read()
        if not ret or frame is None:
            print("[Error] Camera stopped delivering frames.")
            break

        # Keep the camera image untouched for display and recording. Applying
        # CLAHE to the whole frame made the demo look processed and can distort
        # the green-channel signal used by rPPG.
        raw_frame = frame.copy()
        frame_number += 1

        frame_mean = float(np.mean(raw_frame))
        frame_std = float(np.std(raw_frame))
        if not first_frame_stats_logged:
            print(
                f"[Demo] First frame pixel statistics: "
                f"mean={frame_mean:.2f}, std={frame_std:.2f}"
            )
            first_frame_stats_logged = True

        if is_black_camera_frame(raw_frame):
            black_frame_count += 1
        else:
            black_frame_count = 0

        detections = occupant_detector.detect(raw_frame)
        seat_map = occupant_detector.get_seat_map(detections)
        _, driver_info = driver_monitor.analyze(raw_frame, draw=False)

        # The demo recorder owns the single combined HUD. rPPG must return
        # analysis only, otherwise its own bottom-left text overlaps the demo HUD.
        frame, vitals_info = rppg_monitor.analyze(
            raw_frame.copy(), draw_overlay=False
        )

        # Occupant boxes
        frame = occupant_detector.draw(frame, detections)

        # Alerts
        new_alerts  = []
        new_alerts += alert_engine.process_driver_state(driver_info)
        new_alerts += alert_engine.process_vitals(vitals_info)
        new_alerts += alert_engine.process_occupants(seat_map)
        alerts = alert_engine.get_active_alerts()

        # Draw HUD
        elapsed = time.time() - start
        frame = draw_hud(frame, driver_info, vitals_info, seat_map, alerts, elapsed)

        # A camera can open successfully yet deliver a blank image. Detect this
        # explicitly so a black preview is not mistaken for a rendering issue.
        if black_frame_count >= 5:
            frame = draw_camera_warning(
                frame,
                "CAMERA FEED IS BLACK - NO IMAGE RECEIVED",
            )
            if black_frame_count == 5:
                print(
                    "[Error] Camera opened but is delivering black frames. "
                    "Check the live Camo preview, phone connection and selected lens."
                )

        # Write frame
        if writer:
            writer.write(frame)

        _update_thermal_input()
        mode = CAMERA_VIEW["mode"]
        if mode == "thermal":
            shown = _thermal_preview(
                CAMERA_VIEW["thermal_frame"], fw, fh, CAMERA_VIEW["thermal_error"]
            )
        elif mode == "both":
            half_w = max(1, fw // 2)
            rgb_panel = cv2.resize(frame, (half_w, fh), interpolation=cv2.INTER_AREA)
            thermal_panel = _thermal_preview(
                CAMERA_VIEW["thermal_frame"], fw - half_w, fh, CAMERA_VIEW["thermal_error"]
            )
            shown = np.hstack((rgb_panel, thermal_panel))
            cv2.line(shown, (half_w, 0), (half_w, fh), C_WHITE, 2)
        else:
            shown = frame.copy()
        shown = _draw_camera_selector(shown)
        cv2.imshow(WINDOW_NAME, shown)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
        print(f"[Demo] Saved to {out_path}")
    thermal_source = CAMERA_VIEW.get("thermal_source")
    if thermal_source is not None:
        thermal_source.close()
    CAMERA_VIEW.update({"mode": "rgb", "thermal_source": None,
                        "thermal_attempted": False, "thermal_error": None,
                        "thermal_frame": None, "last_thermal_read": 0.0})
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_demo()