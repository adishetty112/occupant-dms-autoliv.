"""ONNX Runtime adapter for a thermal-specific driver perception model.

The model checkpoint is trained separately from the existing RGB models. Its
single output tensor must contain five values in this exact order:
[face_probability, left_eye_open_probability, right_eye_open_probability,
 relative_yaw_degrees, relative_pitch_degrees].

Probabilities are in [0, 1]. Yaw/pitch are degrees relative to a forward-facing
driver pose. This repository does not yet contain trained thermal weights.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .frame import ThermalFrame
from .preprocessing import prepare_thermal_input


class ThermalModelError(RuntimeError):
    """Raised when thermal model loading or inference fails."""


class ThermalOnnxDriverModel:
    OUTPUT_FIELDS = (
        "face_probability",
        "left_eye_open_probability",
        "right_eye_open_probability",
        "yaw_degrees",
        "pitch_degrees",
    )

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_width: int = 224,
        input_height: int = 224,
        value_min: float | None = None,
        value_max: float | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Thermal ONNX model not found: {self.model_path}")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ThermalModelError(
                "onnxruntime is required for thermal inference; install it with "
                "'python -m pip install onnxruntime'"
            ) from exc

        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.value_min = value_min
        self.value_max = value_max
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=providers or ["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ThermalModelError(f"Could not load thermal ONNX model: {exc}") from exc

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1:
            raise ThermalModelError(
                f"Thermal model must have exactly one input; found {len(inputs)}"
            )
        if len(outputs) != 1:
            raise ThermalModelError(
                f"Thermal model must have exactly one output tensor; found {len(outputs)}"
            )

        input_meta = inputs[0]
        if len(input_meta.shape) != 4:
            raise ThermalModelError(
                "Thermal model input must be rank-4 NCHW [1, 1, H, W]"
            )
        channel_dim = input_meta.shape[1]
        if isinstance(channel_dim, int) and channel_dim != 1:
            raise ThermalModelError(
                f"Thermal model must accept one channel; input shape is {input_meta.shape}"
            )
        if isinstance(input_meta.shape[2], int) and input_meta.shape[2] > 0:
            self.input_height = int(input_meta.shape[2])
        if isinstance(input_meta.shape[3], int) and input_meta.shape[3] > 0:
            self.input_width = int(input_meta.shape[3])

        self.input_name = input_meta.name
        self.output_name = outputs[0].name

    def predict(self, frame: ThermalFrame) -> dict[str, float]:
        """Run inference and validate the thermal model output contract."""
        tensor = prepare_thermal_input(
            frame,
            input_width=self.input_width,
            input_height=self.input_height,
            value_min=self.value_min,
            value_max=self.value_max,
        )
        try:
            raw_output: Any = self.session.run(
                [self.output_name],
                {self.input_name: tensor},
            )[0]
        except Exception as exc:
            raise ThermalModelError(f"Thermal ONNX inference failed: {exc}") from exc

        values = np.asarray(raw_output, dtype=np.float32).reshape(-1)
        if values.size != len(self.OUTPUT_FIELDS):
            raise ThermalModelError(
                "Thermal model output contract mismatch: expected 5 values "
                f"{self.OUTPUT_FIELDS}, received shape {np.asarray(raw_output).shape}"
            )
        if not np.isfinite(values).all():
            raise ThermalModelError("Thermal model returned NaN or infinite values")

        face, left_eye, right_eye, yaw, pitch = map(float, values)
        for field, probability in (
            ("face_probability", face),
            ("left_eye_open_probability", left_eye),
            ("right_eye_open_probability", right_eye),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ThermalModelError(
                    f"Thermal model {field} must be in [0, 1], received {probability}"
                )
        if abs(yaw) > 90.0 or abs(pitch) > 90.0:
            raise ThermalModelError(
                "Thermal model yaw/pitch outputs must be within [-90, 90] degrees"
            )

        return dict(zip(self.OUTPUT_FIELDS, map(float, values)))
