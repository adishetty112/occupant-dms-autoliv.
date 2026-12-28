from __future__ import annotations

import csv
import json
import random
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from torch.utils.data import DataLoader, Dataset


# Run from the repository root. Override SFTL_ROOT if your dataset is elsewhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    __import__("os").environ.get(
        "SFTL_ROOT", r"C:\Datasets\SF-TL54\sftl\gray"
    )
)
MANIFEST = REPO_ROOT / "data" / "processed" / "sftl_gray_manifest.jsonl"
CHECKPOINT = Path(os.environ.get("SFTL_CHECKPOINT", str(REPO_ROOT / "models" / "thermal_landmarks_resnet18_best.pt")))
OUTPUT_DIR = Path(os.environ.get("SFTL_VISUAL_OUTPUT", str(REPO_ROOT / "reports" / "sftl_test_visuals_aug")))

IMAGE_WIDTH = 256
IMAGE_HEIGHT = 192
BATCH_SIZE = 16
SEED = 42

GROUPS = {
    "chin": (0, 17),
    "left_eyebrow": (17, 22),
    "right_eyebrow": (22, 27),
    "nose_bridge": (27, 31),
    "nose_tip": (31, 36),
    "left_eye": (36, 42),
    "right_eye": (42, 48),
    "lips": (48, 54),
}


class TestDataset(Dataset):
    def __init__(self) -> None:
        if not MANIFEST.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {MANIFEST}\n"
                "Run tools/prepare_sftl_manifest.py first."
            )
        if not DATA_ROOT.is_dir():
            raise FileNotFoundError(f"SF-TL54 data folder not found: {DATA_ROOT}")

        self.rows: list[dict] = []
        with MANIFEST.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") == "test":
                    self.rows.append(row)

        if not self.rows:
            raise RuntimeError("No test records found in the manifest.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = DATA_ROOT / row["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")

        if image.ndim == 3:
            if image.shape[2] != 3:
                raise RuntimeError(
                    f"Expected 3-channel replicated grayscale image: {image_path}"
                )
            if not (
                np.array_equal(image[:, :, 0], image[:, :, 1])
                and np.array_equal(image[:, :, 1], image[:, :, 2])
            ):
                raise RuntimeError(f"Image channels are not identical: {image_path}")
            gray = image[:, :, 0]
        elif image.ndim == 2:
            gray = image
        else:
            raise RuntimeError(f"Unexpected image shape {image.shape}: {image_path}")

        original_height, original_width = gray.shape[:2]
        if (
            original_width != int(row["width"])
            or original_height != int(row["height"])
        ):
            raise RuntimeError(f"Manifest/image dimensions differ: {image_path}")

        resized = cv2.resize(
            gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        )
        rgb = np.repeat(resized.astype(np.float32)[None, :, :] / 255.0, 3, axis=0)

        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        tensor = torch.from_numpy((rgb - mean) / std)

        landmarks = np.asarray(
            [
                [0.0, 0.0] if point is None else point
                for point in row["landmarks_xy_norm"]
            ],
            dtype=np.float32,
        )
        mask = np.asarray(row["landmark_mask"], dtype=bool)

        if landmarks.shape != (54, 2) or mask.shape != (54,):
            raise RuntimeError(f"Expected 54 landmarks and masks: {image_path}")

        return (
            tensor,
            torch.tensor(row["face_box_xyxy_norm"], dtype=torch.float32),
            torch.from_numpy(landmarks),
            torch.from_numpy(mask),
            row["image"],
        )


class ThermalLandmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 112)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.backbone(x))


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    cx, cy, width, height = box.astype(np.float32)
    return np.clip(
        [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
        0.0,
        1.0,
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    left_top = np.maximum(a[:2], b[:2])
    right_bottom = np.minimum(a[2:], b[2:])
    wh = np.maximum(right_bottom - left_top, 0.0)
    intersection = float(wh[0] * wh[1])
    area_a = float(np.maximum(a[2:] - a[:2], 0.0).prod())
    area_b = float(np.maximum(b[2:] - b[:2], 0.0).prod())
    return intersection / max(area_a + area_b - intersection, 1e-8)


def load_model(device: torch.device) -> tuple[ThermalLandmarkNet, dict]:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    checkpoint = torch.load(
        CHECKPOINT, map_location=device, weights_only=False
    )
    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def choose_visual_indices(errors: np.ndarray, count: int = 16) -> list[int]:
    """Select the eight largest-error cases and eight spread across the test set."""
    order = np.argsort(errors)
    worst = list(order[-8:][::-1])
    spread_positions = np.linspace(0, len(order) - 1, num=8, dtype=int)
    spread = [int(order[position]) for position in spread_positions]

    selected: list[int] = []
    for index in worst + spread:
        if index not in selected:
            selected.append(index)

    # Fill any duplicate slots with the next-highest-error examples.
    for index in order[::-1]:
        if len(selected) >= count:
            break
        if int(index) not in selected:
            selected.append(int(index))
    return selected[:count]


def draw_overlay(
    row: dict,
    prediction: np.ndarray,
    error_px: float,
    output_path: Path,
) -> None:
    image_path = DATA_ROOT / row["image"]
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Cannot reopen image: {image_path}")

    if raw.ndim == 3:
        canvas = cv2.cvtColor(raw[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        canvas = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

    height, width = canvas.shape[:2]
    predicted_points = prediction[4:].reshape(54, 2)
    predicted_box = xywh_to_xyxy(prediction[:4])

    gt_box = np.asarray(row["face_box_xyxy_norm"], dtype=np.float32)
    gt_p1 = (int(round(gt_box[0] * width)), int(round(gt_box[1] * height)))
    gt_p2 = (int(round(gt_box[2] * width)), int(round(gt_box[3] * height)))
    pr_p1 = (
        int(round(predicted_box[0] * width)),
        int(round(predicted_box[1] * height)),
    )
    pr_p2 = (
        int(round(predicted_box[2] * width)),
        int(round(predicted_box[3] * height)),
    )

    # Ground truth: red points and yellow box. Prediction: green crosses and blue box.
    cv2.rectangle(canvas, gt_p1, gt_p2, (0, 255, 255), 2)
    cv2.rectangle(canvas, pr_p1, pr_p2, (255, 0, 0), 2)

    for point, valid in zip(row["landmarks_xy_norm"], row["landmark_mask"]):
        if valid and point is not None:
            xy = (int(round(point[0] * width)), int(round(point[1] * height)))
            cv2.circle(canvas, xy, 3, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    for point in predicted_points:
        xy = (
            int(round(np.clip(point[0], 0, 1) * width)),
            int(round(np.clip(point[1], 0, 1) * height)),
        )
        cv2.drawMarker(
            canvas, xy, (0, 255, 0), cv2.MARKER_CROSS, 9, 1,
            line_type=cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, 0), (width, 58), (25, 25, 25), -1)
    cv2.putText(
        canvas,
        f"Mean landmark error: {error_px:.2f}px",
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"GT red/yellow | Prediction green/blue",
        (8, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Could not save overlay: {output_path}")


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset = TestDataset()
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    model, checkpoint = load_model(device)

    record_errors: list[float] = []
    record_ious: list[float] = []
    group_errors: dict[str, list[float]] = {name: [] for name in GROUPS}
    predictions: list[np.ndarray] = []
    rows: list[dict] = []

    with torch.inference_mode():
        for images, _, landmarks, masks, image_names in loader:
            outputs = model(images.to(device)).cpu().numpy()
            landmarks_np = landmarks.numpy()
            masks_np = masks.numpy()

            for batch_index, image_name in enumerate(image_names):
                row = dataset.rows[len(rows)]
                pred = outputs[batch_index]
                pred_points = pred[4:].reshape(54, 2)

                width = int(row["width"])
                height = int(row["height"])
                scale = np.asarray([width, height], dtype=np.float32)

                distances = np.linalg.norm(
                    (pred_points - landmarks_np[batch_index]) * scale,
                    axis=1,
                )
                valid = masks_np[batch_index]
                if not valid.any():
                    raise RuntimeError(f"No valid landmarks: {image_name}")

                record_error = float(distances[valid].mean())
                record_errors.append(record_error)
                predictions.append(pred.copy())
                rows.append(row)

                gt_box = np.asarray(row["face_box_xyxy_norm"], dtype=np.float32)
                pred_box = xywh_to_xyxy(pred[:4])
                record_ious.append(box_iou(pred_box, gt_box))

                for group_name, (start, end) in GROUPS.items():
                    group_mask = valid[start:end]
                    if group_mask.any():
                        group_errors[group_name].extend(
                            distances[start:end][group_mask].tolist()
                        )

    errors = np.asarray(record_errors, dtype=np.float64)
    all_group_values = [value for values in group_errors.values() for value in values]
    all_points = np.asarray(all_group_values, dtype=np.float64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overlay_dir = OUTPUT_DIR / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "test_image_errors.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "subject_id", "mean_landmark_error_px", "face_box_iou"])
        for row, error, iou in zip(rows, record_errors, record_ious):
            writer.writerow([
                row["image"], row["subject_id"], f"{error:.5f}", f"{iou:.6f}"
            ])

    selected = choose_visual_indices(errors, count=16)
    tiles: list[np.ndarray] = []

    for display_index, dataset_index in enumerate(selected, start=1):
        row = rows[dataset_index]
        error = record_errors[dataset_index]
        filename = (
            f"{display_index:02d}_err_{error:.2f}_"
            f"{Path(row['image']).stem}.jpg"
        )
        overlay_path = overlay_dir / filename
        draw_overlay(row, predictions[dataset_index], error, overlay_path)

        image = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
        tiles.append(cv2.resize(image, (464, 348), interpolation=cv2.INTER_AREA))

    columns = 4
    tile_height, tile_width = 348, 464
    rows_count = (len(tiles) + columns - 1) // columns
    montage = np.zeros(
        (rows_count * tile_height, columns * tile_width, 3), dtype=np.uint8
    )

    for index, tile in enumerate(tiles):
        row_index, col_index = divmod(index, columns)
        y0, x0 = row_index * tile_height, col_index * tile_width
        montage[y0:y0 + tile_height, x0:x0 + tile_width] = tile

    montage_path = OUTPUT_DIR / "montage.jpg"
    if not cv2.imwrite(str(montage_path), montage):
        raise RuntimeError(f"Could not save montage: {montage_path}")

    print("\n===== TEST VISUAL AUDIT =====")
    print("Test images:", len(rows))
    print("Test subjects:", len({row["subject_id"] for row in rows}))
    print("Mean image-level landmark error:", f"{errors.mean():.3f}px")
    print("Median image-level landmark error:", f"{np.median(errors):.3f}px")
    print("95th percentile image-level error:", f"{np.percentile(errors, 95):.3f}px")
    print("PCK <= 5px:", f"{np.mean(all_points <= 5) * 100:.2f}%")
    print("PCK <= 10px:", f"{np.mean(all_points <= 10) * 100:.2f}%")
    print("Mean face-box IoU:", f"{np.mean(record_ious):.4f}")

    print("\nMean landmark error by group:")
    for name, values in group_errors.items():
        print(f"  {name}: {np.mean(values):.3f}px")

    print("\nSaved montage:", montage_path)
    print("Saved individual overlays:", overlay_dir)
    print("Saved per-image metrics:", csv_path)
    print("Checkpoint validation error:", checkpoint.get("best_val_error_px"))


if __name__ == "__main__":
    main()
