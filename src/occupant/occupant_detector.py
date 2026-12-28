"""Basic person/pet detection using the pretrained COCO YOLOv8 model.

This module does NOT identify age groups, infants, seat positions or seatbelts.
Those require a dedicated labelled model and seat-specific geometry.
"""
from __future__ import annotations

from pathlib import Path

import cv2
from ultralytics import YOLO


PET_CLASSES = {15, 16, 17, 18, 19}  # COCO: cat, dog, horse, sheep, cow
CLASS_COLORS = {
    "person": (0, 255, 0),
    "pet": (255, 165, 0),
}


class OccupantDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.5):
        project_root = Path(__file__).resolve().parents[2]
        requested_path = Path(model_path)
        if not requested_path.is_absolute():
            requested_path = project_root / requested_path
        self.model = YOLO(str(requested_path))
        self.confidence = float(confidence)
        print(f"[OccupantDetector] Model loaded: {requested_path}")
        print("[OccupantDetector] Capability: person/pet only (no age or seatbelt classification)")

    def detect(self, frame):
        """Return only supported COCO occupant-like detections."""
        if frame is None or frame.size == 0:
            return []

        results = self.model(frame, conf=self.confidence, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id == 0:
                    label = "person"
                elif cls_id in PET_CLASSES:
                    label = "pet"
                else:
                    # Ignore unrelated COCO classes. They are not "empty seats".
                    continue

                confidence = float(box.conf[0])
                bbox = [float(value) for value in box.xyxy[0].tolist()]
                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3),
                    "bbox": bbox,
                    "class_id": cls_id,
                })
        return detections

    def draw(self, frame, detections):
        """Draw person/pet detections without inventing age labels."""
        for detection in detections:
            x1, y1, x2, y2 = [int(v) for v in detection["bbox"]]
            label = detection["label"]
            color = CLASS_COLORS.get(label, (255, 255, 255))
            text = f"{label.upper()} {detection['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, text, (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
            )
        return frame

    def get_seat_map(self, detections):
        """Return a frame-level count, not a physical seat map."""
        people = sum(item["label"] == "person" for item in detections)
        pets = sum(item["label"] == "pet" for item in detections)
        return {
            "total_occupied": people + pets,
            "persons_detected": people,
            "pets_detected": pets,
            "detections": detections,
            "mapping_type": "frame_level_count_not_seat_assignment",
        }


if __name__ == "__main__":
    detector = OccupantDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("[ERROR] Cannot open webcam")

    print("[INFO] Press Q to quit")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = detector.detect(frame)
            frame = detector.draw(frame, detections)
            summary = detector.get_seat_map(detections)
            cv2.putText(
                frame,
                f"People: {summary['persons_detected']}  Pets: {summary['pets_detected']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )
            cv2.imshow("Person and Pet Detection (not seat assignment)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
