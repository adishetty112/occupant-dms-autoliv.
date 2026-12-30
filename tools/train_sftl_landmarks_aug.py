from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


# Fine-tune the validated baseline. Never overwrite the original checkpoint.
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get(
    "SFTL_ROOT", r"C:\Datasets\SF-TL54\sftl\gray"
))
MANIFEST = ROOT / "data" / "processed" / "sftl_gray_manifest.jsonl"
BASE_CHECKPOINT = ROOT / "models" / "thermal_landmarks_resnet18_best.pt"
OUTPUT_CHECKPOINT = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.pt"

INPUT_WIDTH = 256
INPUT_HEIGHT = 192
BATCH_SIZE = 16
MAX_EPOCHS = 35
PATIENCE = 7
LEARNING_RATE = 2e-5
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Unreadable image: {path}")
    if image.ndim == 3:
        if image.shape[2] != 3:
            raise RuntimeError(f"Unexpected image channels: {image.shape}")
        if not (
            np.array_equal(image[:, :, 0], image[:, :, 1])
            and np.array_equal(image[:, :, 1], image[:, :, 2])
        ):
            raise RuntimeError(f"Image is not replicated grayscale: {path}")
        image = image[:, :, 0]
    if image.ndim != 2 or image.dtype != np.uint8:
        raise RuntimeError(f"Expected uint8 grayscale image, got {image.dtype} {image.shape}")
    return image


def apply_geometry(
    image: np.ndarray,
    points: np.ndarray,
    point_mask: np.ndarray,
    box_xyxy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one affine transform consistently to pixels, points, and box."""
    height, width = image.shape
    angle = random.uniform(-8.0, 8.0)
    scale = random.uniform(0.94, 1.06)
    tx = random.uniform(-0.025, 0.025) * width
    ty = random.uniform(-0.025, 0.025) * height

    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0), angle, scale
    )
    matrix[0, 2] += tx
    matrix[1, 2] += ty

    transformed = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    point_pixels = points * np.asarray([width, height], dtype=np.float32)
    homogeneous = np.concatenate(
        [point_pixels, np.ones((54, 1), dtype=np.float32)], axis=1
    )
    transformed_points = homogeneous @ matrix.T
    inside = (
        (transformed_points[:, 0] >= 0)
        & (transformed_points[:, 0] < width)
        & (transformed_points[:, 1] >= 0)
        & (transformed_points[:, 1] < height)
    )
    new_mask = point_mask & inside
    new_points = np.zeros((54, 2), dtype=np.float32)
    new_points[new_mask] = (
        transformed_points[new_mask]
        / np.asarray([width, height], dtype=np.float32)
    )

    x1, y1, x2, y2 = box_xyxy
    corners = np.asarray(
        [[x1 * width, y1 * height],
         [x2 * width, y1 * height],
         [x2 * width, y2 * height],
         [x1 * width, y2 * height]],
        dtype=np.float32,
    )
    corners_h = np.concatenate(
        [corners, np.ones((4, 1), dtype=np.float32)], axis=1
    )
    moved = corners_h @ matrix.T
    bx1 = float(np.clip(moved[:, 0].min(), 0, width - 1))
    by1 = float(np.clip(moved[:, 1].min(), 0, height - 1))
    bx2 = float(np.clip(moved[:, 0].max(), 0, width - 1))
    by2 = float(np.clip(moved[:, 1].max(), 0, height - 1))

    if bx2 - bx1 < 2 or by2 - by1 < 2:
        # The chosen transform should not normally reach this fallback.
        return image, points, point_mask, box_xyxy

    new_box = np.asarray(
        [bx1 / width, by1 / height, bx2 / width, by2 / height],
        dtype=np.float32,
    )
    return transformed, new_points, new_mask, new_box


def apply_thermal_appearance(
    image: np.ndarray,
    points: np.ndarray,
    point_mask: np.ndarray,
    box_xyxy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Thermal intensity, sensor-noise, blur, and small occlusion simulation."""
    x = image.astype(np.float32) / 255.0

    # Fixed-range intensity variation; coordinates are unaffected.
    gamma = random.uniform(0.82, 1.20)
    contrast = random.uniform(0.82, 1.18)
    brightness = random.uniform(-0.08, 0.08)
    x = np.power(np.clip(x, 0.0, 1.0), gamma)
    x = np.clip((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    if random.random() < 0.65:
        sigma = random.uniform(0.003, 0.025)
        noise = np.random.normal(0.0, sigma, x.shape).astype(np.float32)
        x = np.clip(x + noise, 0.0, 1.0)

    image = np.rint(x * 255.0).astype(np.uint8)

    if random.random() < 0.10:
        image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.2, 0.8))

    # A small rectangular obstruction. Points hidden by it are excluded from loss.
    if random.random() < 0.25:
        height, width = image.shape
        bx1, by1, bx2, by2 = box_xyxy
        face_w = max(1, int((bx2 - bx1) * width))
        face_h = max(1, int((by2 - by1) * height))
        rect_w = max(3, int(face_w * random.uniform(0.035, 0.10)))
        rect_h = max(3, int(face_h * random.uniform(0.035, 0.10)))

        cx = random.uniform(bx1 * width, bx2 * width)
        cy = random.uniform(by1 * height, by2 * height)
        x1 = int(np.clip(cx - rect_w / 2, 0, width - 1))
        y1 = int(np.clip(cy - rect_h / 2, 0, height - 1))
        x2 = int(np.clip(x1 + rect_w, x1 + 1, width))
        y2 = int(np.clip(y1 + rect_h, y1 + 1, height))

        fill = int(np.clip(
            float(np.mean(image)) + random.uniform(-18, 18), 0, 255
        ))
        image[y1:y2, x1:x2] = fill

        point_pixels = points * np.asarray([width, height], dtype=np.float32)
        covered = (
            (point_pixels[:, 0] >= x1)
            & (point_pixels[:, 0] < x2)
            & (point_pixels[:, 1] >= y1)
            & (point_pixels[:, 1] < y2)
        )
        point_mask = point_mask & ~covered
        points = points.copy()
        points[~point_mask] = 0.0

    return image, point_mask


def to_model_tensor(image: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(
        image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA
    )
    rgb = np.repeat(
        resized.astype(np.float32)[None, :, :] / 255.0, 3, axis=0
    )
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return torch.from_numpy((rgb - mean) / std)


class SFTLDataset(Dataset):
    def __init__(self, split: str, augment: bool) -> None:
        self.augment = augment
        self.rows: list[dict] = []
        with MANIFEST.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row["split"] == split:
                        self.rows.append(row)
        if not self.rows:
            raise RuntimeError(f"No manifest entries for split {split}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = DATA_ROOT / row["image"]
        image = read_gray(image_path)

        height, width = image.shape
        if width != int(row["width"]) or height != int(row["height"]):
            raise RuntimeError(f"Image/manifest size mismatch: {image_path}")

        points = np.asarray(
            [
                [0.0, 0.0] if point is None else point
                for point in row["landmarks_xy_norm"]
            ],
            dtype=np.float32,
        )
        point_mask = np.asarray(row["landmark_mask"], dtype=bool)
        box = np.asarray(row["face_box_xyxy_norm"], dtype=np.float32)

        if points.shape != (54, 2) or point_mask.shape != (54,):
            raise RuntimeError(f"Invalid 54-point annotation: {image_path}")

        if self.augment:
            if random.random() < 0.85:
                image, points, point_mask, box = apply_geometry(
                    image, points, point_mask, box
                )
            image, point_mask = apply_thermal_appearance(
                image, points, point_mask, box
            )
            points[~point_mask] = 0.0

        if int(point_mask.sum()) < 30:
            raise RuntimeError(f"Too few visible target points: {image_path}")

        # Baseline model predicts box as normalized cx, cy, width, height.
        x1, y1, x2, y2 = box
        box_cxcywh = np.asarray(
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1],
            dtype=np.float32,
        )

        sizes = torch.tensor([width, height], dtype=torch.float32)

        return (
            to_model_tensor(image),
            torch.from_numpy(box_cxcywh),
            torch.from_numpy(points),
            torch.from_numpy(point_mask),
            sizes,
        )


class ThermalLandmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 112)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.backbone(x))


def calculate_loss(
    prediction: torch.Tensor,
    bbox: torch.Tensor,
    landmarks: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_bbox = prediction[:, :4]
    pred_landmarks = prediction[:, 4:].reshape(-1, 54, 2)

    bbox_loss = F.smooth_l1_loss(pred_bbox, bbox)
    point_loss = F.smooth_l1_loss(
        pred_landmarks, landmarks, reduction="none"
    )
    valid = mask.unsqueeze(-1).expand_as(point_loss)
    landmark_loss = (point_loss * valid).sum() / valid.sum().clamp_min(1)
    total = bbox_loss + 5.0 * landmark_loss
    return total, bbox_loss.detach(), landmark_loss.detach()


@torch.inference_mode()
def validate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_images = 0
    total_pixel_error = 0.0
    total_valid_points = 0

    for images, boxes, landmarks, masks, sizes in loader:
        images = images.to(device, non_blocking=True)
        boxes = boxes.to(device, non_blocking=True)
        landmarks = landmarks.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        sizes = sizes.to(device, non_blocking=True)

        predictions = model(images)
        loss, _, _ = calculate_loss(predictions, boxes, landmarks, masks)

        pred_points = predictions[:, 4:].reshape(-1, 54, 2)
        distances = torch.linalg.vector_norm(
            (pred_points - landmarks) * sizes.unsqueeze(1), dim=2
        )

        total_loss += loss.item() * images.size(0)
        total_images += images.size(0)
        total_pixel_error += (distances * masks).sum().item()
        total_valid_points += masks.sum().item()

    return (
        total_loss / max(total_images, 1),
        total_pixel_error / max(total_valid_points, 1),
    )


def main() -> None:
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Activate the CUDA-enabled .venv.")
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest missing: {MANIFEST}")
    if not BASE_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Baseline checkpoint missing: {BASE_CHECKPOINT}. "
            "Copy your already-trained baseline checkpoint into models/."
        )

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting from baseline:", BASE_CHECKPOINT)
    print("New checkpoint:", OUTPUT_CHECKPOINT)

    train_data = SFTLDataset("train", augment=True)
    val_data = SFTLDataset("val", augment=False)
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    model = ThermalLandmarkNet().to(device)
    baseline = torch.load(
        BASE_CHECKPOINT, map_location="cpu", weights_only=False
    )
    model.load_state_dict(baseline["model_state_dict"], strict=True)
    baseline_val_error = float(baseline.get("best_val_error_px", float("inf")))
    print("Loaded baseline validation error:", baseline_val_error)

    # Keep the original model as the fallback unless augmentation fine-tuning
    # beats its validation error. This prevents replacing it with a worse model.
    torch.save(baseline, OUTPUT_CHECKPOINT)
    print("Initialized augmented output with baseline fallback.")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )

    OUTPUT_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    best_val_error = baseline_val_error
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        sum_loss = 0.0
        seen = 0

        for images, boxes, landmarks, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            boxes = boxes.to(device, non_blocking=True)
            landmarks = landmarks.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(images)
            loss, _, _ = calculate_loss(
                predictions, boxes, landmarks, masks
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; stopping.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            sum_loss += loss.item() * images.size(0)
            seen += images.size(0)

        train_loss = sum_loss / max(seen, 1)
        val_loss, val_error = validate(model, val_loader, device)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_loss:.6f} | "
            f"Val landmark error: {val_error:.3f} px | "
            f"LR: {optimizer.param_groups[0]['lr']:.7f}",
            flush=True,
        )

        # Save the best validation checkpoint only. Baseline file is untouched.
        if np.isfinite(val_error) and val_error < best_val_error:
            best_val_error = val_error
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_width": INPUT_WIDTH,
                    "image_height": INPUT_HEIGHT,
                    "landmark_count": 54,
                    "output_count": 112,
                    "best_val_error_px": best_val_error,
                    "initial_checkpoint": str(BASE_CHECKPOINT),
                    "augmentation": {
                        "rotation_degrees": 8,
                        "scale_range": [0.94, 1.06],
                        "translation_fraction": 0.025,
                        "gamma_range": [0.82, 1.20],
                        "contrast_range": [0.82, 1.18],
                        "brightness_range": [-0.08, 0.08],
                        "gaussian_noise_probability": 0.65,
                        "small_occlusion_probability": 0.25,
                    },
                },
                OUTPUT_CHECKPOINT,
            )
            print("  Saved augmented checkpoint.", flush=True)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.", flush=True)
            break

    print("\nFine-tuning completed.")
    print("Best augmented validation error:", f"{best_val_error:.3f} px")
    print("Checkpoint:", OUTPUT_CHECKPOINT)
    print("Original baseline checkpoint was not modified.")


if __name__ == "__main__":
    main()
