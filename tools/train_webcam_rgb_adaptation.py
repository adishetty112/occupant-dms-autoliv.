"""Fine-tune a SEPARATE webcam/RGB landmark model from MediaPipe pseudo-labels.

The original thermal checkpoint is only an initialization and is never modified.
Pseudo-label validation error is not human-ground-truth accuracy.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "webcam_rgb_adaptation"
MANIFEST = DATA_ROOT / "manifest.jsonl"
THERMAL_INIT = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.pt"
OUTPUT = ROOT / "models" / "webcam_rgb_landmarks_resnet18.pt"
WIDTH, HEIGHT = 256, 192
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class ThermalLandmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 112)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.backbone(x))


class WebcamDataset(Dataset):
    def __init__(self, split: str, augment: bool = False) -> None:
        self.augment = augment
        if not MANIFEST.is_file():
            raise FileNotFoundError(
                f"Webcam dataset missing: {MANIFEST}. Run "
                "tools/collect_webcam_rgb_pseudolabels.py first."
            )
        self.rows = [
            json.loads(line)
            for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["split"] == split
        ]
        if not self.rows:
            raise RuntimeError(
                f"No {split} frames found. Collect train frames, press V, "
                "then collect validation frames."
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = DATA_ROOT / row["image"]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")

        points = np.asarray(row["landmarks_xy_norm"], dtype=np.float32)
        mask = np.asarray(row["landmark_mask"], dtype=bool)
        box = np.asarray(row["face_box_xyxy_norm"], dtype=np.float32)
        if points.shape != (54, 2) or mask.shape != (54,) or int(mask.sum()) < 30:
            raise RuntimeError(f"Invalid 54-point pseudo-label record: {path}")

        if self.augment:
            x = image.astype(np.float32) / 255.0
            gamma = random.uniform(0.85, 1.18)
            contrast = random.uniform(0.85, 1.15)
            brightness = random.uniform(-0.05, 0.05)
            x = np.power(np.clip(x, 0.0, 1.0), gamma)
            x = np.clip((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
            image = np.rint(x * 255.0).astype(np.uint8)

        resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        three = np.repeat(resized[None, :, :].astype(np.float32) / 255.0, 3, axis=0)
        tensor = torch.from_numpy((three - MEAN) / STD)

        x1, y1, x2, y2 = box
        bbox = np.asarray(
            [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1],
            dtype=np.float32,
        )
        size = torch.tensor([image.shape[1], image.shape[0]], dtype=torch.float32)
        return (
            tensor,
            torch.from_numpy(bbox),
            torch.from_numpy(points),
            torch.from_numpy(mask),
            size,
        )


def loss_fn(pred, boxes, points, masks):
    bbox_loss = F.smooth_l1_loss(pred[:, :4], boxes)
    pred_points = pred[:, 4:].reshape(-1, 54, 2)
    point_loss = F.smooth_l1_loss(pred_points, points, reduction="none")
    valid = masks.unsqueeze(-1).expand_as(point_loss)
    landmark_loss = (point_loss * valid).sum() / valid.sum().clamp_min(1)
    return bbox_loss + 5.0 * landmark_loss


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    total_error = 0.0
    total_points = 0
    for images, _boxes, points, masks, sizes in loader:
        pred = model(images.to(device)).cpu()
        distances = torch.linalg.vector_norm(
            (pred[:, 4:].reshape(-1, 54, 2) - points) * sizes.unsqueeze(1),
            dim=2,
        )
        total_error += (distances * masks).sum().item()
        total_points += masks.sum().item()
    return total_error / max(total_points, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("epochs and batch-size must be positive integers.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Activate your CUDA-enabled .venv.")
    if not THERMAL_INIT.is_file():
        raise FileNotFoundError(f"Thermal initialization checkpoint missing: {THERMAL_INIT}")

    train_data = WebcamDataset("train", augment=True)
    val_data = WebcamDataset("val", augment=False)
    if len(train_data) < 30 or len(val_data) < 10:
        raise SystemExit(
            f"Need at least 30 train and 10 val frames; found "
            f"{len(train_data)} train / {len(val_data)} val."
        )

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"Frames: train={len(train_data)}, val={len(val_data)}")
    print("Training labels: MediaPipe pseudo-labels (not human-verified).")

    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    model = ThermalLandmarkNet().to(device)
    init = torch.load(THERMAL_INIT, map_location="cpu", weights_only=False)
    model.load_state_dict(init["model_state_dict"], strict=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    best = float("inf")
    stale = 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        count = 0
        for images, boxes, points, masks, _sizes in train_loader:
            images = images.to(device, non_blocking=True)
            boxes = boxes.to(device, non_blocking=True)
            points = points.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(images)
            loss = loss_fn(pred, boxes, points, masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; stopped.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * images.size(0)
            count += images.size(0)

        val_error = validate(model, val_loader, device)
        scheduler.step(val_error)
        train_loss = running / max(count, 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.6f} "
            f"| pseudo_val_landmark_error={val_error:.3f}px "
            f"| lr={optimizer.param_groups[0]['lr']:.7f}",
            flush=True,
        )

        if np.isfinite(val_error) and val_error < best:
            best = val_error
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_width": WIDTH,
                    "image_height": HEIGHT,
                    "landmark_count": 54,
                    "output_count": 112,
                    "best_pseudo_val_error_px": best,
                    "initial_checkpoint": str(THERMAL_INIT),
                    "training_source": "RGB webcam with MediaPipe pseudo-labels",
                },
                OUTPUT,
            )
            print("  Saved separate webcam checkpoint.", flush=True)
        else:
            stale += 1
            if stale >= 4:
                print("Early stopping.")
                break

    print("Best pseudo-label validation error:", f"{best:.3f}px")
    print("Webcam checkpoint:", OUTPUT)
    print("Thermal checkpoint was not modified.")
    print("Reminder: this score measures agreement with MediaPipe labels, not ground truth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
