import cv2
import mediapipe as mp
from ultralytics import YOLO
import numpy as np
from scipy.spatial import distance
from pathlib import Path
import tomllib

from .face_attribute import FaceAttributeModel, TemporalSunglassesGate

# --- Constants ---
DEFAULT_CONFIG = {
    "ear_closed": 0.22,
    "ear_consecutive_frames": 20,
    "perclos_window_frames": 90,
    "perclos_threshold": 0.8,
    "yaw_threshold_degrees": 20.0,
    "occlusion_frames": 30,
    "attribute_model_path": "models/face_attrib_net.onnx",
    "attribute_inference_interval_frames": 3,
    "attribute_cpu_threads": 2,
    "sunglasses_enter_threshold": 0.65,
    "sunglasses_exit_threshold": 0.30,
    "sunglasses_enter_predictions": 2,
    "sunglasses_exit_predictions": 2,
    "sunglasses_history_size": 3,
}


def load_drowsiness_config():
    """Load the repository configuration while preserving safe defaults."""
    path = Path(__file__).resolve().parents[2] / "config" / "drowsiness.toml"
    try:
        with path.open("rb") as config_file:
            raw = tomllib.load(config_file)
        merged = DEFAULT_CONFIG.copy()
        merged.update(raw.get("drowsiness", {}))
        merged.update(raw.get("vision", {}))
        return merged
    except (OSError, tomllib.TOMLDecodeError):
        return DEFAULT_CONFIG.copy()


# --- MediaPipe Setup ---
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Eye landmark indices (MediaPipe 468 landmarks)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Nose and face boundary for head pose
NOSE_TIP     = 4
CHIN         = 152
LEFT_EAR_PT  = 234
RIGHT_EAR_PT = 454
LEFT_MOUTH   = 287
RIGHT_MOUTH  = 57


# --- EAR Calculation ---
def calculate_ear(landmarks, eye_indices, image_w, image_h):
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * image_w, lm.y * image_h))

    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C) if C > 1e-6 else None


def eye_measurement_is_reliable(frame, landmarks, config):
    """Conservatively assess whether both eye regions contain visible detail.

    Face Mesh may hallucinate plausible landmarks behind sunglasses.  Therefore
    landmark geometry alone is never treated as proof of eye visibility.  This
    checks local texture, edge detail, and eye-to-cheek brightness contrast.
    It is a visibility gate, NOT a trained sunglasses classifier; ambiguous
    frames fail closed so EAR/PERCLOS are not calculated from guessed landmarks.
    """
    h, w = frame.shape[:2]
    face_width = abs(landmarks[RIGHT_EAR_PT].x - landmarks[LEFT_EAR_PT].x)
    if not np.isfinite(face_width) or face_width <= 0:
        return False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    widths, texture, edge_detail, contrast = [], [], [], []
    for eye in (LEFT_EYE, RIGHT_EYE):
        points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in eye], dtype=np.float32)
        if (not np.isfinite(points).all() or (points < 0).any()
                or (points[:, 0] >= w).any() or (points[:, 1] >= h).any()):
            return False

        widths.append(float(np.linalg.norm(points[0] - points[3]) / max(face_width * w, 1.0)))
        x1, y1 = np.floor(points.min(axis=0) - 3).astype(int)
        x2, y2 = np.ceil(points.max(axis=0) + 4).astype(int)
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        roi = gray[y1:y2, x1:x2]
        if roi.size < 16 or min(roi.shape) < 3:
            return False

        texture.append(float(roi.std()))
        edge_detail.append(float(cv2.Laplacian(roi, cv2.CV_64F).var()))

        # Compare each eye patch with nearby upper-cheek skin. Dark lenses often
        # suppress eye-region brightness; relative contrast is safer than an
        # absolute brightness threshold across different skin tones/lighting.
        cx = int(points[:, 0].mean())
        cy = int(points[:, 1].mean())
        cheek_y1 = min(h - 1, max(0, y2 + max(2, int(0.025 * h))))
        cheek_y2 = min(h, cheek_y1 + max(4, int(0.035 * h)))
        cheek_x1 = max(0, cx - max(3, int(0.025 * w)))
        cheek_x2 = min(w, cx + max(3, int(0.025 * w)))
        cheek = gray[cheek_y1:cheek_y2, cheek_x1:cheek_x2]
        if cheek.size:
            contrast.append(float(np.median(cheek) - np.median(roi)))
        else:
            contrast.append(0.0)

    geometry_ok = min(widths) >= config["min_eye_width_fraction"]
    detail_ok = (
        min(texture) >= config["min_eye_roi_stddev"]
        and min(edge_detail) >= config.get("min_eye_edge_variance", 2.0)
    )
    # A dark, low-detail patch on BOTH sides is a strong occlusion clue.  Do not
    # reject solely for darkness: lighting and natural skin variation differ.
    dark_lens_hint = (
        min(contrast) >= config.get("min_eye_cheek_contrast", 18.0)
        and min(texture) < config.get("dark_lens_max_texture", 22.0)
    )
    return geometry_ok and detail_ok and not dark_lens_hint


# --- Head Pose Estimation ---
def get_head_pose(landmarks, image_w, image_h):
    face_3d = []
    face_2d = []

    key_indices = [1, 9, 57, 130, 287, 359]

    for idx in key_indices:
        lm = landmarks[idx]
        x, y = int(lm.x * image_w), int(lm.y * image_h)
        face_2d.append([x, y])
        face_3d.append([x, y, lm.z])

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    focal_length = image_w
    cam_matrix = np.array([
        [focal_length, 0, image_w / 2],
        [0, focal_length, image_h / 2],
        [0, 0, 1]
    ])
    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(
        face_3d, face_2d, cam_matrix, dist_matrix
    )

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angles[0] * 360
    yaw   = angles[1] * 360
    roll  = angles[2] * 360

    return pitch, yaw, roll


# --- Main Driver Monitor Class ---
class DriverMonitor:
    def __init__(self, config=None):
        self.config = config or load_drowsiness_config()
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            static_image_mode=False
        )
        self.ear_counter     = 0
        self.yolo = YOLO("yolov8n.pt")
        self.perclos_buffer  = []
        self.driver_state    = "alert"
        self.unreliable_eye_frames = 0

        print("[DriverMonitor] Initialized with MediaPipe Face Mesh")

    def analyze(self, frame, draw=True):
        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        state_info = {
            "state":      "no_face",
            "ear":        None,
            "perclos":    None,
            "yaw":        None,
            "pitch":      None,
            "alert":      None,
            "vision_status": "unavailable",
            "eyes_reliable": False,
        }

        if not result.multi_face_landmarks:
            return frame, state_info

        landmarks = result.multi_face_landmarks[0].landmark

        if not eye_measurement_is_reliable(frame, landmarks, self.config):
            self.unreliable_eye_frames += 1
            self.ear_counter = 0
            if self.unreliable_eye_frames >= self.config["occlusion_frames"]:
                state_info.update({
                    "state": "vision_unavailable",
                    "vision_status": "occluded",
                    "alert": "VISION OCCLUDED - USE BACKUP SENSORS",
                })
            else:
                state_info.update({"state": "face_detected", "vision_status": "checking"})
            return (self._draw(frame, state_info) if draw else frame), state_info

        self.unreliable_eye_frames = 0

        # --- EAR ---
        left_ear  = calculate_ear(landmarks, LEFT_EYE,  w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
        if left_ear is None or right_ear is None:
            state_info.update({"state": "face_detected", "vision_status": "checking"})
            return (self._draw(frame, state_info) if draw else frame), state_info
        ear       = (left_ear + right_ear) / 2.0

        # --- PERCLOS ---
        eye_closed = 1 if ear < self.config["ear_closed"] else 0
        self.perclos_buffer.append(eye_closed)
        if len(self.perclos_buffer) > self.config["perclos_window_frames"]:
            self.perclos_buffer.pop(0)
        perclos = sum(self.perclos_buffer) / len(self.perclos_buffer)

        # --- Head Pose ---
        pitch, yaw, roll = get_head_pose(landmarks, w, h)

        # --- EAR consecutive frames ---
        if ear < self.config["ear_closed"]:
            self.ear_counter += 1
        else:
            self.ear_counter = 0

        # --- Determine Driver State ---
        alert_msg = None

        if self.ear_counter >= self.config["ear_consecutive_frames"]:
            self.driver_state = "sleeping"
            alert_msg = "ALERT: Driver Sleeping!"
        elif perclos >= self.config["perclos_threshold"]:
            self.driver_state = "drowsy"
            alert_msg = "WARNING: Driver Drowsy!"
        elif abs(yaw) > self.config["yaw_threshold_degrees"]:
            self.driver_state = "distracted"
            alert_msg = "WARNING: Driver Distracted!"
        else:
            self.driver_state = "alert"

        state_info = {
            "state":   self.driver_state,
            "ear":     round(ear, 3),
            "perclos": round(perclos, 3),
            "yaw":     round(yaw, 2),
            "pitch":   round(pitch, 2),
            "alert":   alert_msg,
            "vision_status": "available",
            "eyes_reliable": True,
        }

        # Phone detection using YOLOv8
        yolo_results = self.yolo(frame, conf=0.4, verbose=False)
        for result in yolo_results:
            for box in result.boxes:
                if int(box.cls[0]) == 67:  # COCO class 67 = cell phone
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, "PHONE DETECTED",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)
                    self.driver_state = "phone_use"
                    state_info["state"] = "phone_use"
                    state_info["alert"] = "ALERT: Phone Use Detected!"

        # --- Draw on Frame ---
        if draw:
            frame = self._draw(frame, state_info)
        return frame, state_info

    def _draw(self, frame, info):
        state   = info["state"]
        ear     = info["ear"]
        perclos = info["perclos"]
        yaw     = info["yaw"]
        alert   = info["alert"]

        # State color
        color_map = {
            "alert":              (0, 255, 0),
            "drowsy":             (0, 165, 255),
            "sleeping":           (0, 0, 255),
            "distracted":         (0, 255, 255),
            "phone_use":          (0, 0, 255),
            "no_face":            (128, 128, 128),
            "face_detected":      (255, 255, 0),
            "vision_unavailable": (0, 0, 255),
        }
        color = color_map.get(state, (255, 255, 255))

        # HUD
        cv2.putText(frame, f"State   : {state.upper()}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"EAR     : {ear}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"PERCLOS : {perclos}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Yaw     : {yaw} deg",
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Alert banner
        if alert:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
            cv2.putText(frame, alert,
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        return frame


# --- Quick Test ---
if __name__ == "__main__":
    monitor = DriverMonitor()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        exit()

    print("[INFO] Webcam opened successfully")
    print("[INFO] Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame")
            break

        try:
            frame, info = monitor.analyze(frame)
            print(f"state={info['state']} ear={info['ear']} perclos={info['perclos']} vision={info['vision_status']}")
        except Exception as e:
            print(f"[ERROR] {e}")
            break

        cv2.imshow("Driver Monitor", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Done")