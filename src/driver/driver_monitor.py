import cv2
import mediapipe as mp
from ultralytics import YOLO
import numpy as np
from scipy.spatial import distance
from pathlib import Path
import tomllib
import time

from .face_attribute import FaceAttributeModel, TemporalSunglassesGate
from .temporal_conditions import (
    EyeStateDebouncer,
    HeadTurnDebouncer,
    RollingClosedEyeRatio,
    SustainedConditionTimer,
    SustainedEyeClosureTimer,
    SpeedGatedSidewaysDistraction,
    classify_drowsiness_eye_state,
)
from .daydreaming import DaydreamingMonitor

# --- Constants ---
DEFAULT_CONFIG = {
    "ear_closed": 0.22,
    "sleep_closed_seconds": 3.0,
    "sleep_max_observation_gap_seconds": 0.75,
    "perclos_window_seconds": 10.0,
    "perclos_min_coverage_seconds": 6.0,
    "perclos_threshold": 0.25,
    "drowsy_confirm_seconds": 0.5,
    "drowsy_recovery_seconds": 0.4,
    "perclos_max_sample_gap_seconds": 1.0,
    "ear_open": 0.28,
    "yaw_calibration_frames": 45,
    "head_turn_enter_degrees": 25.0,
    "head_turn_exit_degrees": 15.0,
    "head_turn_persist_seconds": 0.5,
    "head_turn_clear_seconds": 0.25,
    "head_turn_history_size": 3,
    "head_pitch_enter_degrees": 20.0,
    "head_pitch_exit_degrees": 12.0,
    "attribute_model_path": "models/face_attrib_net.onnx",
    "attribute_inference_interval_frames": 3,
    "attribute_cpu_threads": 2,
    "sunglasses_enter_threshold": 0.65,
    "sunglasses_exit_threshold": 0.30,
    "sunglasses_enter_predictions": 2,
    "sunglasses_exit_predictions": 2,
    "sunglasses_history_size": 3,
    "eye_closed_probability": 0.20,
    "eye_open_probability": 0.50,
    "daydreaming_seconds": 10.0,
    "daydreaming_rearm_seconds": 2.0,
    "daydream_pose_stability_seconds": 0.5,
    "daydream_max_yaw_span_degrees": 5.0,
    "daydream_max_pitch_span_degrees": 5.0,
    "daydream_neutral_yaw_degrees": 12.0,
    "daydream_neutral_pitch_degrees": 10.0,
    "daydream_gaze_center_x": 0.5,
    "daydream_gaze_center_y": 0.5,
    "daydream_gaze_horizontal_tolerance": 0.18,
    "daydream_gaze_vertical_tolerance": 0.25,
    "daydream_gaze_grace_seconds": 0.35,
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


def face_geometry_is_valid(landmarks, image_w, image_h):
    """Reject malformed/degenerate face landmarks before attribute inference."""
    if landmarks is None or len(landmarks) < 100:
        return False
    points = np.asarray(
        [(float(point.x) * image_w, float(point.y) * image_h) for point in landmarks],
        dtype=np.float32,
    )
    if not np.isfinite(points).all():
        return False
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    return (x_max - x_min) >= 40 and (y_max - y_min) >= 40


# --- Head Pose Estimation ---
def get_head_pose(landmarks, image_w, image_h):
    """Estimate head pose using a fixed canonical 3-D face model.

    The previous implementation incorrectly mixed pixel-space x/y values with
    MediaPipe's normalized z coordinate in the 3-D model. The resulting pose
    was not geometrically meaningful.
    """
    image_points = np.asarray([
        (landmarks[1].x * image_w, landmarks[1].y * image_h),       # nose
        (landmarks[152].x * image_w, landmarks[152].y * image_h),   # chin
        (landmarks[33].x * image_w, landmarks[33].y * image_h),     # left eye outer
        (landmarks[263].x * image_w, landmarks[263].y * image_h),   # right eye outer
        (landmarks[61].x * image_w, landmarks[61].y * image_h),     # left mouth
        (landmarks[291].x * image_w, landmarks[291].y * image_h),   # right mouth
    ], dtype=np.float64)

    model_points = np.asarray([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ], dtype=np.float64)

    focal_length = float(image_w)
    camera_matrix = np.asarray([
        [focal_length, 0.0, image_w / 2.0],
        [0.0, focal_length, image_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None, None, None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    sy = float(np.sqrt(
        rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2
    ))
    singular = sy < 1e-6
    if not singular:
        x_angle = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y_angle = np.arctan2(-rotation_matrix[2, 0], sy)
        z_angle = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        x_angle = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        y_angle = np.arctan2(-rotation_matrix[2, 0], sy)
        z_angle = 0.0

    pitch, yaw, roll = np.degrees([x_angle, y_angle, z_angle])
    return float(pitch), float(yaw), float(roll)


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
        self.ear_counter = 0  # retained for backward-compatible diagnostics
        self.perclos_buffer = []
        self.driver_state = "alert"
        self.unreliable_eye_frames = 0
        self.eye_state_filter = EyeStateDebouncer(
            # The continuous 3-second timer is the persistence filter. Start
            # counting on the first confident bilateral-closed observation.
            closed_confirm_frames=1,
            open_confirm_frames=1,
            uncertain_hold_seconds=0.10,
        )
        # Separate, more tolerant eye-state path for PERCLOS. It must not alter
        # the stricter eye-state path or the 3-second sleeping timer.
        self.drowsy_eye_state_filter = EyeStateDebouncer(
            closed_confirm_frames=1,
            open_confirm_frames=1,
            uncertain_hold_seconds=0.15,
        )
        self.eye_closure_timer = SustainedEyeClosureTimer(
            required_seconds=self.config.get("sleep_closed_seconds", 3.0),
            maximum_observation_gap_seconds=self.config.get(
                "sleep_max_observation_gap_seconds", 0.75
            ),
        )
        self.closed_eye_ratio = RollingClosedEyeRatio(
            window_seconds=self.config.get("perclos_window_seconds", 30.0),
            minimum_coverage_seconds=self.config.get("perclos_min_coverage_seconds", 25.0),
            maximum_sample_gap_seconds=self.config.get(
                "perclos_max_sample_gap_seconds", 1.0
            ),
        )
        self.drowsy_timer = SustainedConditionTimer(
            required_seconds=self.config.get("drowsy_confirm_seconds", 0.5),
        )
        # Once eyes reopen, clear a stale drowsiness label quickly even while
        # older closures are still present in the rolling ratio window.
        self.drowsy_recovery_timer = SustainedConditionTimer(
            required_seconds=self.config.get("drowsy_recovery_seconds", 0.4),
        )
        self.head_turn_filter = HeadTurnDebouncer(
            enter_degrees=self.config.get("head_turn_enter_degrees", 25.0),
            exit_degrees=self.config.get("head_turn_exit_degrees", 15.0),
            persist_seconds=self.config.get("head_turn_persist_seconds", 0.5),
            clear_seconds=self.config.get("head_turn_clear_seconds", 0.25),
            history_size=self.config.get("head_turn_history_size", 3),
            pitch_enter_degrees=self.config.get("head_pitch_enter_degrees", 20.0),
            pitch_exit_degrees=self.config.get("head_pitch_exit_degrees", 12.0),
        )
        self.sideways_distraction_filter = SpeedGatedSidewaysDistraction(
            speed_threshold_kmh=self.config.get("distraction_speed_threshold_kmh", 40.0),
            required_seconds=self.config.get("sideways_distraction_seconds", 10.0),
            yaw_enter_degrees=self.config.get("head_turn_enter_degrees", 25.0),
            yaw_exit_degrees=self.config.get("head_turn_exit_degrees", 15.0),
            maximum_observation_gap_seconds=self.config.get(
                "sideways_distraction_max_gap_seconds", 0.75
            ),
        )

        self.project_root = Path(__file__).resolve().parents[2]
        yolo_path = self.project_root / "yolov8n.pt"
        self.yolo = YOLO(str(yolo_path))

        model_path = self.project_root / self.config.get(
            "attribute_model_path", "models/face_attrib_net.onnx"
        )
        self.attribute_model = None
        self.attribute_model_error = None
        self.attribute_model_status = "available"
        try:
            self.attribute_model = FaceAttributeModel(
                model_path,
                cpu_threads=self.config.get("attribute_cpu_threads", 2),
            )
            print(f"[DriverMonitor] Face attribute model loaded: {model_path}")
        except FileNotFoundError as exc:
            self.attribute_model_status = "model_missing"
            self.attribute_model_error = str(exc)
            print(f"[DriverMonitor] ERROR: {self.attribute_model_error}")
        except Exception as exc:
            self.attribute_model_status = "model_error"
            self.attribute_model_error = str(exc)
            print(f"[DriverMonitor] ERROR: {self.attribute_model_error}")

        self.sunglasses_gate = TemporalSunglassesGate(
            enter_threshold=self.config.get("sunglasses_enter_threshold", 0.65),
            exit_threshold=self.config.get("sunglasses_exit_threshold", 0.30),
            enter_predictions=self.config.get("sunglasses_enter_predictions", 2),
            exit_predictions=self.config.get("sunglasses_exit_predictions", 2),
            history_size=self.config.get("sunglasses_history_size", 3),
        )
        self.attribute_frame_count = 0
        self.attribute_last = None
        self.visibility_last = None
        self.no_face_frames = 0
        self.yaw_baseline_samples = []
        self.yaw_baseline_degrees = None
        self.pitch_baseline_samples = []
        self.pitch_baseline_degrees = None
        self.daydreaming_monitor = DaydreamingMonitor(self.config)

        print("[DriverMonitor] Initialized with MediaPipe Face Mesh")

    def _update_head_pose(self, landmarks, image_w, image_h):
        """Calibrate neutral pose, then detect sustained yaw or pitch deviation."""
        pose = get_head_pose(landmarks, image_w, image_h)
        if pose[0] is None:
            filtered = self.head_turn_filter.update(None)
            return {
                "pitch": None,
                "pitch_raw": None,
                "yaw_raw": None,
                "yaw": filtered["yaw"],
                "head_pose_calibrated": (
                    self.yaw_baseline_degrees is not None
                    and self.pitch_baseline_degrees is not None
                ),
                "head_turn_active": filtered["active"],
                "head_turn_candidate_seconds": filtered["candidate_seconds"],
            }

        raw_pitch, raw_yaw, _roll = pose
        calibrated = (
            self.yaw_baseline_degrees is not None
            and self.pitch_baseline_degrees is not None
        )
        if not calibrated:
            self.yaw_baseline_samples.append(float(raw_yaw))
            self.pitch_baseline_samples.append(float(raw_pitch))
            required = max(10, int(self.config.get("yaw_calibration_frames", 45)))
            if (
                len(self.yaw_baseline_samples) >= required
                and len(self.pitch_baseline_samples) >= required
            ):
                self.yaw_baseline_degrees = float(
                    np.median(self.yaw_baseline_samples[-required:])
                )
                self.pitch_baseline_degrees = float(
                    np.median(self.pitch_baseline_samples[-required:])
                )
                self.head_turn_filter.reset()
            return {
                "pitch": 0.0,
                "pitch_raw": float(raw_pitch),
                "yaw_raw": float(raw_yaw),
                "yaw": 0.0,
                "head_pose_calibrated": (
                    self.yaw_baseline_degrees is not None
                    and self.pitch_baseline_degrees is not None
                ),
                "head_turn_active": False,
                "head_turn_candidate_seconds": 0.0,
            }

        relative_yaw = float(raw_yaw - self.yaw_baseline_degrees)
        relative_pitch = float(raw_pitch - self.pitch_baseline_degrees)
        filtered = self.head_turn_filter.update(
            relative_yaw,
            pitch_degrees=relative_pitch,
        )
        return {
            "pitch": filtered["pitch"],
            "pitch_raw": float(raw_pitch),
            "yaw_raw": float(raw_yaw),
            "yaw": filtered["yaw"],
            "head_pose_calibrated": True,
            "head_turn_active": filtered["active"],
            "head_turn_candidate_seconds": filtered["candidate_seconds"],
        }

    def _detect_phone(self, frame):
        """Detect the COCO cell-phone class independently of eye visibility."""
        detected_box = None
        try:
            results = self.yolo(frame, conf=0.4, verbose=False)
            for result in results:
                for box in result.boxes:
                    if int(box.cls[0]) == 67:  # COCO class 67: cell phone
                        detected_box = [int(v) for v in box.xyxy[0].tolist()]
                        return detected_box
        except Exception as exc:
            print(f"[DriverMonitor] Phone detector error: {exc}")
        return detected_box

    def _predict_eye_visibility(self, frame, landmarks):
        """Classify sunglasses with FaceAttribNet and debounce its probability."""
        if self.attribute_model is None or self.attribute_model_status != "available":
            unavailable_status = (
                self.attribute_model_status
                if self.attribute_model_status in ("model_missing", "model_error")
                else "model_missing"
            )
            return {
                "vision_status": unavailable_status,
                "eye_visibility": unavailable_status,
                "eyes_reliable": False,
                "attributes": {},
                "sunglasses_probability": None,
            }

        if not face_geometry_is_valid(landmarks, frame.shape[1], frame.shape[0]):
            return {
                "vision_status": "checking",
                "eye_visibility": "checking",
                "eyes_reliable": False,
                "attributes": {},
                "sunglasses_probability": None,
            }

        self.attribute_frame_count += 1
        interval = max(1, int(self.config.get("attribute_inference_interval_frames", 3)))
        should_infer = self.attribute_last is None or (
            self.attribute_frame_count % interval == 0
        )

        if should_infer:
            try:
                prediction = self.attribute_model.predict(frame, landmarks)
            except Exception as exc:
                self.attribute_model_error = str(exc)
                self.attribute_model_status = "model_error"
                return {
                    "vision_status": "model_error",
                    "eye_visibility": "model_error",
                    "eyes_reliable": False,
                    "attributes": {},
                    "sunglasses_probability": None,
                }

            if prediction is None:
                return {
                    "vision_status": "checking",
                    "eye_visibility": "checking",
                    "eyes_reliable": False,
                    "attributes": {},
                    "sunglasses_probability": None,
                }

            self.attribute_last = prediction
            self.visibility_last = self.sunglasses_gate.update(
                prediction["sunglasses"]
            )

        if self.visibility_last is None or self.attribute_last is None:
            status = "checking"
        else:
            status = self.visibility_last["status"]

        if status == "sunglasses":
            vision_status = "occluded"
        elif status == "visible":
            vision_status = "available"
        else:
            vision_status = "checking"

        attributes = self.attribute_last or {}
        left_open = attributes.get("left_eye_open")
        right_open = attributes.get("right_eye_open")
        eye_state = "uncertain"
        if left_open is not None and right_open is not None:
            closed_limit = float(self.config.get("eye_closed_probability", 0.20))
            open_limit = float(self.config.get("eye_open_probability", 0.65))
            if left_open <= closed_limit and right_open <= closed_limit:
                eye_state = "closed"
            elif max(left_open, right_open) >= open_limit:
                # One clearly open eye is enough to reject a bilateral sleep
                # closure. EAR remains a fallback for mixed/uncertain scores.
                eye_state = "open"

        return {
            "vision_status": vision_status,
            "eye_visibility": status,
            "eyes_reliable": vision_status == "available",
            "eye_state": eye_state,
            "attributes": attributes,
            "sunglasses_probability": (
                self.visibility_last["probability"]
                if self.visibility_last is not None else None
            ),
        }

    def analyze(
        self,
        frame,
        draw=True,
        vehicle_speed_kmh=None,
        vehicle_speed_status="unavailable",
    ):
        if frame is None:
            raise ValueError("DriverMonitor received an empty frame")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Unsupported camera frame shape: {frame.shape}")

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
            daydream_info = self.daydreaming_monitor.update(
                None,
                face_valid=False,
                head_pose_calibrated=False,
                yaw=None,
                pitch=None,
                eye_state="uncertain",
            )
            self.no_face_frames += 1
            self.ear_counter = 0
            self.eye_state_filter.reset()
            self.drowsy_eye_state_filter.reset()
            self.eye_closure_timer.reset()
            self.closed_eye_ratio.reset()
            self.drowsy_timer.reset()
            self.drowsy_recovery_timer.reset()
            self.head_turn_filter.update(None)
            self.sideways_distraction_filter.reset()
            self.perclos_buffer.clear()
            self.driver_state = "no_face"
            state_info.update(daydream_info)
            # Do not carry a previous driver's eyewear state across a prolonged
            # loss of face tracking. The next detected face must be reclassified.
            if self.no_face_frames >= 15:
                self.attribute_last = None
                self.visibility_last = None
                self.sunglasses_gate.reset()
                self.yaw_baseline_samples.clear()
                self.yaw_baseline_degrees = None
                self.pitch_baseline_samples.clear()
                self.pitch_baseline_degrees = None
                self.head_turn_filter.reset()
                self.daydreaming_monitor.reset_session()
            return (self._draw(frame, state_info) if draw else frame), state_info

        self.no_face_frames = 0
        landmarks = result.multi_face_landmarks[0].landmark
        head_info = self._update_head_pose(landmarks, w, h)
        sideways_info = self.sideways_distraction_filter.update(
            vehicle_speed_kmh,
            (
                head_info["yaw"]
                if head_info["yaw_raw"] is not None
                else None
            ),
        )
        sideways_fields = {
            "vehicle_speed_kmh": vehicle_speed_kmh,
            "vehicle_speed_status": str(vehicle_speed_status),
            "sideways_distraction_active": sideways_info["active"],
            "sideways_distraction_elapsed_seconds": round(
                sideways_info["elapsed_seconds"], 2
            ),
            "sideways_distraction_status": sideways_info["status"],
            "sideways_distraction_threshold_seconds": (
                self.sideways_distraction_filter.required_seconds
            ),
        }

        # Phone detection is independent of eye visibility. Previously the
        # function returned early for sunglasses before this detector ran.
        phone_box = self._detect_phone(frame)
        state_info["phone_detected"] = phone_box is not None
        if phone_box is not None:
            x1, y1, x2, y2 = phone_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "PHONE DETECTED", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        visibility = self._predict_eye_visibility(frame, landmarks)
        attributes = visibility.get("attributes", {})
        state_info.update({
            "vision_status": visibility["vision_status"],
            "eyes_reliable": visibility["eyes_reliable"],
            "eye_visibility": visibility["eye_visibility"],
            "sunglasses_probability": visibility.get("sunglasses_probability"),
            "eyeglasses_probability": attributes.get("eyeglasses"),
            "left_eye_open_probability": attributes.get("left_eye_open"),
            "right_eye_open_probability": attributes.get("right_eye_open"),
            "eye_state": visibility.get("eye_state", "uncertain"),
            "pitch": head_info["pitch"],
            "pitch_raw": head_info["pitch_raw"],
            "yaw": head_info["yaw"],
            "yaw_raw": head_info["yaw_raw"],
            "head_pose_calibrated": head_info["head_pose_calibrated"],
            "head_turn_active": head_info["head_turn_active"],
            "head_turn_candidate_seconds": head_info["head_turn_candidate_seconds"],
        })
        state_info.update(sideways_fields)

        if visibility["vision_status"] != "available":
            daydream_info = self.daydreaming_monitor.update(
                None,
                face_valid=False,
                head_pose_calibrated=False,
                yaw=None,
                pitch=None,
                eye_state="uncertain",
            )
            state_info.update(daydream_info)
            self.ear_counter = 0
            self.eye_state_filter.reset()
            self.drowsy_eye_state_filter.reset()
            self.eye_closure_timer.reset()
            self.closed_eye_ratio.reset()
            self.drowsy_timer.reset()
            self.drowsy_recovery_timer.reset()
            self.perclos_buffer.clear()
            self.driver_state = "vision_unavailable" if visibility["vision_status"] in (
                "occluded", "model_missing", "model_error"
            ) else "face_detected"

            if visibility["vision_status"] == "occluded":
                state_info.update({
                    "state": "vision_unavailable",
                    "alert": "DARK SUNGLASSES DETECTED - EYE MONITORING UNAVAILABLE",
                })
            elif visibility["vision_status"] == "model_missing":
                state_info.update({
                    "state": "vision_unavailable",
                    "alert": "EYE ATTRIBUTE MODEL MISSING - RUN MODEL DOWNLOAD",
                })
            elif visibility["vision_status"] == "model_error":
                state_info.update({
                    "state": "vision_unavailable",
                    "alert": "EYE ATTRIBUTE MODEL ERROR - CHECK MODEL INSTALLATION",
                })
            else:
                state_info.update({
                    "state": "face_detected",
                    "alert": "CHECKING EYE VISIBILITY",
                })

            # A head turn alone is not an alert unless fresh vehicle speed
            # is above 40 km/h and sideways yaw persists for more than 10 seconds.
            if sideways_info["active"]:
                state_info.update({
                    "state": "speed_distraction",
                    "alert": (
                        "ALERT: Sideways distraction above 40 km/h for more "
                        "than 10 seconds."
                    ),
                })

            if phone_box is not None:
                state_info.update({
                    "state": "phone_use",
                    "alert": "ALERT: Phone detected; eye monitoring status shown separately.",
                })
            return (self._draw(frame, state_info) if draw else frame), state_info

        self.unreliable_eye_frames = 0

        # --- Combine learned eye-open scores with two-eye EAR fallback ---
        left_ear = calculate_ear(landmarks, LEFT_EYE, w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
        ear = (
            (left_ear + right_ear) / 2.0
            if left_ear is not None and right_ear is not None else None
        )

        model_eye_state = visibility.get("eye_state", "uncertain")
        raw_eye_state = model_eye_state if model_eye_state in ("open", "closed") else "uncertain"

        # Use EAR only when the learned eye classifier is uncertain. Require
        # BOTH eyes to be below the closure threshold so a wink or head tilt
        # cannot be mistaken for sleeping.
        if raw_eye_state == "uncertain" and left_ear is not None and right_ear is not None:
            ear_closed = float(self.config.get("ear_closed", 0.22))
            ear_open = float(self.config.get("ear_open", max(ear_closed + 0.05, ear_closed * 1.25)))
            if left_ear <= ear_closed and right_ear <= ear_closed:
                raw_eye_state = "closed"
            elif left_ear >= ear_open and right_ear >= ear_open:
                raw_eye_state = "open"

        now = time.monotonic()
        stable_eye_state = self.eye_state_filter.update(raw_eye_state, now=now)
        daydream_info = self.daydreaming_monitor.update(
            landmarks,
            face_valid=face_geometry_is_valid(landmarks, w, h),
            head_pose_calibrated=head_info["head_pose_calibrated"],
            yaw=head_info["yaw"],
            pitch=head_info["pitch"],
            eye_state=stable_eye_state,
            now=now,
        )

        # Drowsiness uses a separate, more permissive classifier and filter.
        # The sleeping timer below continues to use stable_eye_state unchanged.
        drowsy_raw_eye_state = classify_drowsiness_eye_state(
            attributes.get("left_eye_open"),
            attributes.get("right_eye_open"),
            left_ear,
            right_ear,
            closed_probability=float(
                self.config.get("drowsy_eye_closed_probability", 0.45)
            ),
            open_probability=float(
                self.config.get("drowsy_eye_open_probability", 0.60)
            ),
            ear_closed=float(self.config.get("drowsy_ear_closed", 0.25)),
            ear_open=float(self.config.get("drowsy_ear_open", 0.30)),
        )
        stable_drowsy_eye_state = self.drowsy_eye_state_filter.update(
            drowsy_raw_eye_state,
            now=now,
        )

        # Time-weighted rolling closure ratio; uncertain drowsiness samples
        # are excluded rather than silently counted as open.
        self.closed_eye_ratio.update(stable_drowsy_eye_state, now=now)
        perclos = self.closed_eye_ratio.value(now=now)

        # --- Time-based sleeping and drowsiness conditions ---
        eyes_closed = stable_eye_state == "closed"
        closed_duration = self.eye_closure_timer.update(eyes_closed, now=now)
        self.ear_counter = int(round(closed_duration * 1000.0))
        sleeping = self.eye_closure_timer.triggered(now=now)

        drowsy_condition = (
            perclos is not None
            and perclos >= float(self.config.get("perclos_threshold", 0.20))
        )
        drowsy_duration = self.drowsy_timer.update(drowsy_condition, now=now)
        eyes_open_duration = self.drowsy_recovery_timer.update(
            stable_drowsy_eye_state == "open",
            now=now,
        )
        if self.drowsy_recovery_timer.triggered(now=now):
            # Clear immediately after a brief sustained reopening; do not wait
            # for the rest of the 10-second rolling window to age out.
            self.drowsy_timer.reset()
        drowsy = self.drowsy_timer.triggered(now=now)

        # Head-turn state is computed once per frame by the debounced pose path.
        yaw = head_info["yaw"]
        pitch = head_info["pitch"]
        head_turn_active = bool(head_info["head_turn_active"])

        # --- Determine Driver State ---
        alert_msg = None

        if sleeping:
            self.driver_state = "sleeping"
            alert_msg = "CRITICAL: Driver eyes closed continuously for 3 seconds!"
        elif drowsy:
            self.driver_state = "drowsy"
            alert_msg = "WARNING: Sustained closed-eye ratio indicates drowsiness."
        elif sideways_info["active"]:
            self.driver_state = "speed_distraction"
            alert_msg = (
                "ALERT: Sideways distraction above 40 km/h for more "
                "than 10 seconds."
            )
        elif daydream_info["daydreaming_active"]:
            self.driver_state = "daydreaming"
            alert_msg = "DAYDREAMING: Face and eyes looking straight for more than 10 seconds."
        elif not head_info["head_pose_calibrated"]:
            self.driver_state = "calibrating"
            alert_msg = "CALIBRATING HEAD POSE - FACE FORWARD"
        else:
            self.driver_state = "alert"

        state_info = {
            "state": self.driver_state,
            "ear": round(ear, 3) if ear is not None else None,
            "perclos": round(perclos, 3) if perclos is not None else None,
            "closed_eye_ratio": round(perclos, 3) if perclos is not None else None,
            "yaw": round(yaw, 2) if yaw is not None else None,
            "yaw_raw": head_info["yaw_raw"],
            "yaw_baseline": (
                round(self.yaw_baseline_degrees, 2)
                if self.yaw_baseline_degrees is not None else None
            ),
            "head_pose_calibrated": head_info["head_pose_calibrated"],
            "head_turn_active": head_turn_active,
            "head_turn_candidate_seconds": head_info["head_turn_candidate_seconds"],
            **sideways_fields,
            "eyes_closed_seconds": round(closed_duration, 2),
            "sleeping_threshold_seconds": self.eye_closure_timer.required_seconds,
            "sleeping_progress": min(
                1.0, closed_duration / self.eye_closure_timer.required_seconds
            ),
            "drowsy_condition_seconds": round(drowsy_duration, 2),
            "drowsy_threshold": float(self.config.get("perclos_threshold", 0.25)),
            "drowsy_window_seconds": float(self.config.get("perclos_window_seconds", 10.0)),
            "drowsy_recovery_seconds": round(eyes_open_duration, 2),
            "pitch": round(pitch, 2) if pitch is not None else None,
            "alert": alert_msg,
            "vision_status": "available",
            "eyes_reliable": True,
            "eye_visibility": "visible",
            "eye_state": stable_eye_state,
            "raw_eye_state": raw_eye_state,
            "drowsy_eye_state": stable_drowsy_eye_state,
            "drowsy_raw_eye_state": drowsy_raw_eye_state,
            "sunglasses_probability": visibility.get("sunglasses_probability"),
            "eyeglasses_probability": attributes.get("eyeglasses"),
            "left_eye_open_probability": attributes.get("left_eye_open"),
            "right_eye_open_probability": attributes.get("right_eye_open"),
            "phone_detected": phone_box is not None,
        }
        state_info.update(daydream_info)

        # Phone-use object result was computed independently above.
        if phone_box is not None and state_info["state"] not in ("sleeping", "drowsy"):
            self.driver_state = "phone_use"
            state_info["state"] = "phone_use"
            state_info["phone_detected"] = True
            state_info["alert"] = "ALERT: Phone Detected Near Driver!"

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
            "calibrating":         (0, 165, 255),
            "vision_unavailable": (0, 0, 255),
            "speed_distraction": (0, 165, 255),
            "daydreaming": (0, 215, 255),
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
        eye_label = info.get("eye_visibility", info.get("vision_status", "unknown"))
        sunglasses_probability = info.get("sunglasses_probability")
        probability_text = (
            f" ({float(sunglasses_probability):.2f})"
            if sunglasses_probability is not None else ""
        )
        eye_color = (0, 0, 255) if eye_label == "sunglasses" else (255, 255, 255)
        cv2.putText(frame, f"Eyes    : {str(eye_label).upper()}{probability_text}",
                    (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 1)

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