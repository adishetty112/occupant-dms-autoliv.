"""Export the SF-TL54 54-point ResNet18 checkpoint to ONNX.

Run from the repository root:
    python tools/export_sftl_landmarks_onnx.py

The exported graph has input [N,3,192,256] and output [N,112].
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.pt"
DEFAULT_OUTPUT = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.onnx"


class ThermalLandmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 112)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.backbone(x))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    try:
        import onnx
    except ImportError as exc:
        raise SystemExit(
            "ONNX export dependency missing. Run: python -m pip install onnx"
        ) from exc

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    model = ThermalLandmarkNet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    width = int(checkpoint.get("image_width", 256))
    height = int(checkpoint.get("image_height", 192))
    output_count = int(checkpoint.get("output_count", 112))
    if (width, height, output_count) != (256, 192, 112):
        raise SystemExit(
            "Unexpected checkpoint schema: "
            f"width={width}, height={height}, outputs={output_count}; "
            "expected 256x192 and 112 outputs."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros((1, 3, height, width), dtype=torch.float32)
    with torch.inference_mode():
        result = model(sample)
    if tuple(result.shape) != (1, 112):
        raise SystemExit(f"Unexpected model output shape: {tuple(result.shape)}")

    torch.onnx.export(
        model,
        sample,
        str(args.output),
        input_names=["thermal_gray"],
        output_names=["landmark_outputs"],
        dynamic_axes={
            "thermal_gray": {0: "batch"},
            "landmark_outputs": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    exported = onnx.load(str(args.output))
    onnx.checker.check_model(exported)
    print("ONNX export verified.")
    print("Checkpoint:", args.checkpoint)
    print("ONNX model:", args.output)
    print("Input: [N, 3, 192, 256] float32")
    print("Output: [N, 112] float32")
    print("Preprocessing: grayscale / 255, replicate 3 channels, ImageNet normalize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
