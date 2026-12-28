from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get(
    "SFTL_ROOT", r"C:\Datasets\SF-TL54\sftl\gray"
))
MANIFEST = ROOT / "data" / "processed" / "sftl_gray_manifest.jsonl"
BASELINE = ROOT / "models" / "thermal_landmarks_resnet18_best.pt"
AUGMENTED = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.pt"
OUTPUT_DIR = ROOT / "reports" / "sftl_checkpoint_comparison"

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


class TestSet(Dataset):
    def __init__(self) -> None:
        if not MANIFEST.is_file():
            raise FileNotFoundError(f"Manifest missing: {MANIFEST}")
        self.rows = [
            json.loads(line)
            for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["split"] == "test"
        ]
        if len(self.rows) != 576:
            raise RuntimeError(
                f"Expected 576 held-out test samples; found {len(self.rows)}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = DATA_ROOT / row["image"]
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Cannot read test image: {path}")

        if image.ndim == 3:
            if image.shape[2] != 3:
                raise RuntimeError(f"Unexpected image shape: {image.shape}")
            if not (
                np.array_equal(image[:, :, 0], image[:, :, 1])
                and np.array_equal(image[:, :, 1], image[:, :, 2])
            ):
                raise RuntimeError(f"Non-identical gray channels: {path}")
            image = image[:, :, 0]

        height, width = image.shape
        if width != row["width"] or height != row["height"]:
            raise RuntimeError(f"Image/manifest size mismatch: {path}")

        image = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
        rgb = np.repeat(image.astype(np.float32)[None] / 255.0, 3, axis=0)
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        tensor = torch.from_numpy((rgb - mean) / std)

        points = np.asarray(
            [[0.0, 0.0] if point is None else point
             for point in row["landmarks_xy_norm"]],
            dtype=np.float32,
        )
        mask = np.asarray(row["landmark_mask"], dtype=bool)
        return (
            tensor,
            torch.from_numpy(points),
            torch.from_numpy(mask),
            torch.tensor([width, height], dtype=torch.float32),
            row["subject_id"],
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
        0.0, 1.0,
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    lt = np.maximum(a[:2], b[:2])
    rb = np.minimum(a[2:], b[2:])
    wh = np.maximum(rb - lt, 0.0)
    intersection = float(wh[0] * wh[1])
    area_a = float(np.maximum(a[2:] - a[:2], 0.0).prod())
    area_b = float(np.maximum(b[2:] - b[:2], 0.0).prod())
    return intersection / max(area_a + area_b - intersection, 1e-8)


def evaluate(checkpoint_path: Path, loader: DataLoader, dataset: TestSet,
             device: torch.device) -> dict:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    point_errors: list[float] = []
    box_ious: list[float] = []
    subject_errors: dict[str, list[float]] = {}
    group_errors: dict[str, list[float]] = {name: [] for name in GROUPS}
    rows_for_csv: list[dict] = []
    row_index = 0

    with torch.inference_mode():
        for images, landmarks, masks, sizes, subjects, image_names in loader:
            outputs = model(images.to(device)).cpu().numpy()
            landmarks_np = landmarks.numpy()
            masks_np = masks.numpy()
            sizes_np = sizes.numpy()

            for i in range(len(images)):
                row = dataset.rows[row_index]
                row_index += 1
                pred = outputs[i]
                pred_points = pred[4:].reshape(54, 2)
                distances = np.linalg.norm(
                    (pred_points - landmarks_np[i]) * sizes_np[i],
                    axis=1,
                )
                valid = masks_np[i]
                if not valid.any():
                    raise RuntimeError(f"No labelled landmarks: {image_names[i]}")

                valid_distances = distances[valid]
                point_errors.extend(valid_distances.tolist())
                image_error = float(valid_distances.mean())
                subject_errors.setdefault(str(subjects[i]), []).extend(
                    valid_distances.tolist()
                )

                for name, (start, end) in GROUPS.items():
                    group_mask = valid[start:end]
                    if group_mask.any():
                        group_errors[name].extend(
                            distances[start:end][group_mask].tolist()
                        )

                # Manifest face box is xyxy; model predicts cx,cy,w,h.
                predicted_box = xywh_to_xyxy(pred[:4])
                true_box = np.asarray(
                    row["face_box_xyxy_norm"], dtype=np.float32
                )
                iou = box_iou(predicted_box, true_box)
                box_ious.append(iou)

                rows_for_csv.append({
                    "checkpoint": checkpoint_path.name,
                    "image": row["image"],
                    "subject_id": row["subject_id"],
                    "mean_landmark_error_px": image_error,
                    "face_box_iou": iou,
                })

    values = np.asarray(point_errors, dtype=np.float64)
    subject_means = [
        float(np.mean(subject_values))
        for subject_values in subject_errors.values()
    ]

    metrics = {
        "checkpoint": str(checkpoint_path),
        "test_images": len(dataset),
        "test_subjects": len(subject_errors),
        "mean_landmark_error_px": float(values.mean()),
        "median_landmark_error_px": float(np.median(values)),
        "p95_landmark_error_px": float(np.percentile(values, 95)),
        "mean_error_per_subject_px": float(np.mean(subject_means)),
        "pck_5px_percent": float(np.mean(values <= 5.0) * 100),
        "pck_10px_percent": float(np.mean(values <= 10.0) * 100),
        "pck_15px_percent": float(np.mean(values <= 15.0) * 100),
        "mean_face_box_iou": float(np.mean(box_ious)),
        "group_mean_error_px": {
            name: float(np.mean(group_values))
            for name, group_values in group_errors.items()
        },
        "recorded_best_validation_error_px": checkpoint.get(
            "best_val_error_px"
        ),
    }
    return {"metrics": metrics, "rows": rows_for_csv}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare original and augmented SF-TL54 checkpoints on the fixed test set."
    )
    parser.add_argument(
        "--baseline", type=Path, default=BASELINE,
        help="Original baseline checkpoint."
    )
    parser.add_argument(
        "--augmented", type=Path, default=AUGMENTED,
        help="Augmented fine-tuned checkpoint."
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; activate your CUDA-enabled .venv.")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

    dataset = TestSet()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    baseline = evaluate(args.baseline, loader, dataset, device)
    augmented = evaluate(args.augmented, loader, dataset, device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "protocol": (
            "Same untouched 576-image / 32-subject SF-TL54 test split; "
            "same preprocessing and pixel-error calculation for both checkpoints."
        ),
        "baseline": baseline["metrics"],
        "augmented": augmented["metrics"],
    }

    base_error = baseline["metrics"]["mean_landmark_error_px"]
    aug_error = augmented["metrics"]["mean_landmark_error_px"]
    summary["augmented_minus_baseline_error_px"] = aug_error - base_error
    summary["relative_error_change_percent"] = (
        (aug_error - base_error) / base_error * 100.0
    )
    summary["decision"] = (
        "AUGMENTED_IMPROVED"
        if aug_error < base_error
        else "BASELINE_REMAINS_BETTER_OR_EQUAL"
    )

    summary_path = OUTPUT_DIR / "checkpoint_comparison.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = OUTPUT_DIR / "per_image_errors.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "checkpoint", "image", "subject_id",
            "mean_landmark_error_px", "face_box_iou",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(baseline["rows"])
        writer.writerows(augmented["rows"])

    for title, result in (("BASELINE", baseline), ("AUGMENTED", augmented)):
        m = result["metrics"]
        print(f"\n===== {title} TEST RESULTS =====")
        print("Checkpoint:", m["checkpoint"])
        print("Mean landmark error:", f'{m["mean_landmark_error_px"]:.3f} px')
        print("Median landmark error:", f'{m["median_landmark_error_px"]:.3f} px')
        print("95th percentile error:", f'{m["p95_landmark_error_px"]:.3f} px')
        print("Mean error per subject:", f'{m["mean_error_per_subject_px"]:.3f} px')
        print("PCK <= 5 px:", f'{m["pck_5px_percent"]:.2f}%')
        print("PCK <= 10 px:", f'{m["pck_10px_percent"]:.2f}%')
        print("PCK <= 15 px:", f'{m["pck_15px_percent"]:.2f}%')
        print("Mean face-box IoU:", f'{m["mean_face_box_iou"]:.4f}')
        print("Group errors:")
        for name, value in m["group_mean_error_px"].items():
            print(f"  {name}: {value:.3f} px")

    print("\n===== COMPARISON =====")
    print("Augmented minus baseline:", f"{aug_error - base_error:+.3f} px")
    print("Relative error change:",
          f'{summary["relative_error_change_percent"]:+.2f}%')
    print("Decision:", summary["decision"])
    print("Saved:", summary_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
