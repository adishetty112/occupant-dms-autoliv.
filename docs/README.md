# Documentation Index

Start with the root [README](../README.md) for project scope, setup and the
single-command full DMS run.

## Project overview and navigation

- [Repository guide](REPOSITORY_GUIDE.md) — directory responsibilities,
  launcher roles, branch boundaries and preservation rules.
- [Developer tools index](../tools/README.md) — capture, calibration,
  evaluation, training and experimental utility commands.
- [Work completed and remaining status](WORK_COMPLETED_STATUS.md) —
  implementation inventory, experiment status and limitations.
- [Detection classes](detection_classes.md) — supported detection categories.

## Architecture

- [Dual-camera architecture](dual_camera_architecture.md) — RGB and thermal
  responsibilities and current integration limits.
- [Camera preview selector](camera_view_selector.md) — NORMAL RGB, THERMAL
  and BOTH controls.
- [Normal-camera baseline](normal_camera_baseline.md) — reference RGB pipeline.

## Validation and hardware

- [Raspberry Pi validation and dataset collection](pi_validation_and_dataset.md)
  — camera acceptance, calibration, data collection and UART protocol.
- [Sunglasses detection](sunglasses_detection.md) — eyewear handling and
  validation requirements.
- [MLX90640 model](mlx90640_model.md) — thermal-array setup, capture, training
  and deployment constraints.

## Documentation rule

When adding a document, link it here and from the relevant section of the root
README. State whether claims are implemented, unit-tested, hardware-tested,
dataset-evaluated or formally qualified.
