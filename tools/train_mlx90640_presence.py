"""Train a sensor-specific MLX90640 person-presence CNN from labelled captures.

Capture data on the Raspberry Pi using tools/run_mlx90640_capture.py.
Copy data/mlx90640_presence/ to this repository before training.
Keep train and val captures from separate recording sessions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mlx90640_presence_model import MLX90640PresenceNet


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "mlx90640_presence"
OUTPUT = ROOT / "models" / "mlx90640_presence_v1.pt"
LABELS = {"no_person": 0, "person_present": 1}


class MLXDataset(Dataset):
    def __init__(self, split: str, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std
        self.rows = [
            json.loads(line)
            for line in (DATA_ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["split"] == split
        ]
        self.rows = [
            row for row in self.rows
            if row.get("label") in LABELS
            and (DATA_ROOT / row["image"]).is_file()
        ]
        if not self.rows:
            raise RuntimeError(f"No valid {split} MLX90640 samples found.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        frame = np.load(DATA_ROOT / row["image"]).astype(np.float32)
        if frame.shape != (24, 32) or not np.isfinite(frame).all():
            raise RuntimeError(f"Invalid MLX90640 frame: {row['image']}")
        frame = np.clip((frame - self.mean) / self.std, -5.0, 5.0)
        tensor = torch.from_numpy(frame[None, ...].copy())
        label = torch.tensor(LABELS[row["label"]], dtype=torch.long)
        return tensor, label


def load_frames(split: str) -> list[np.ndarray]:
    manifest = DATA_ROOT / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}")
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == split
    ]
    arrays = []
    for row in rows:
        path = DATA_ROOT / row["image"]
        if row.get("label") in LABELS and path.is_file():
            frame = np.load(path).astype(np.float32)
            if frame.shape == (24, 32) and np.isfinite(frame).all():
                arrays.append(frame)
    return arrays


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("epochs and batch-size must be positive.")
    if not torch.cuda.is_available():
        device = torch.device("cpu")
        print("CUDA unavailable; training on CPU.")
    else:
        device = torch.device("cuda")
        print("GPU:", torch.cuda.get_device_name(0))

    train_arrays = load_frames("train")
    val_arrays = load_frames("val")
    train_labels = [
        json.loads(line)["label"]
        for line in (DATA_ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "train"
        and json.loads(line)["label"] in LABELS
    ]
    val_labels = [
        json.loads(line)["label"]
        for line in (DATA_ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "val"
        and json.loads(line)["label"] in LABELS
    ]
    train_counts = {name: train_labels.count(name) for name in LABELS}
    val_counts = {name: val_labels.count(name) for name in LABELS}
    if (
        min(train_counts.values()) < 40
        or min(val_counts.values()) < 20
        or len(train_arrays) < 80
        or len(val_arrays) < 40
    ):
        raise SystemExit(
            f"Insufficient labelled frames. Train counts={train_counts}; "
            f"validation counts={val_counts}. Need at least 40 train and "
            "20 validation frames per class."
        )

    mean = float(np.mean(np.stack(train_arrays)))
    std = float(np.std(np.stack(train_arrays)))
    if not np.isfinite(std) or std < 0.05:
        raise SystemExit("Training data has too little temperature variation.")
    train_data = MLXDataset("train", mean, std)
    val_data = MLXDataset("val", mean, std)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = MLX90640PresenceNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.inference_mode():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                val_loss += criterion(logits, labels).item() * images.size(0)
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += labels.numel()

        accuracy = correct / max(total, 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss / len(train_data):.4f} "
            f"| val_loss={val_loss / len(val_data):.4f} "
            f"| val_accuracy={accuracy * 100:.1f}%",
            flush=True,
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_shape": [1, 24, 32],
                    "mean_c": mean,
                    "std_c": std,
                    "labels": LABELS,
                    "best_val_accuracy": best_accuracy,
                    "sensor": "MLX90640-55FOV",
                },
                OUTPUT,
            )
            print("  Saved best MLX90640 model.")

    print("Best validation accuracy:", f"{best_accuracy * 100:.1f}%")
    print("Model:", OUTPUT)
    print("Validation uses a held-out capture session, not thermal-camera ground-truth annotations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
