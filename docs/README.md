# Documentation Index

Start with the root [README](../README.md) for project scope, setup and demo
commands.

## Project overview and status

- [Repository guide](REPOSITORY_GUIDE.md) — folder responsibilities, branch
  roles, preservation policy and contribution workflow.
- [Work completed and remaining status](WORK_COMPLETED_STATUS.md) — current
  implementation inventory, experiment status and limitations.
- [Detection classes](detection_classes.md) — supported detection categories.

## Architecture

- [Dual-camera architecture](dual_camera_architecture.md) — RGB and thermal
  responsibilities and separation.
- [Normal-camera baseline](normal_camera_baseline.md) — reference RGB pipeline.

## Validation and hardware

- [Raspberry Pi validation and dataset collection](pi_validation_and_dataset.md)
  — camera acceptance, calibration, data collection and UART protocol.
- [Sunglasses detection](sunglasses_detection.md) — eyewear handling and
  validation requirements.
- [MLX90640 model](mlx90640_model.md) — thermal-array setup, capture, training
  and deployment constraints.

## Documentation rule

When adding a new document, link it here and from the relevant section of the
root README. State clearly whether claims are implemented, unit-tested,
hardware-tested, dataset-evaluated or formally qualified.
