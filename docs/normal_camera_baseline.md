# Frozen Normal-Camera Baseline

## Purpose

This branch records the current non-thermal camera implementation as the
reference baseline for the Occupant Detection & Driver Monitoring System.

- Baseline branch: `baseline/normal-camera-v1`
- Source implementation commit: `b2ee088db4784fc21c79246b02c03c7b9203ee71`
- Source branch at freeze: `audit/driver-monitoring-fixes`
- Focused GitHub Actions run: [52337519795](https://github.com/adishetty112/occupant-dms-autoliv./actions/runs/52337519795)
- Result at freeze: 27 focused tests passed (22 eye-condition tests and 5 alert-engine tests).

## Included in this baseline

- Standard webcam / visible-light RGB capture through OpenCV.
- MediaPipe Face Mesh landmarks.
- FaceAttribNet ONNX eye and eyewear attributes.
- Three-second continuous bilateral eye-closure rule for the sleeping state.
- Responsive drowsiness proxy using a 10-second rolling window, 6-second
  minimum valid coverage, 25% closure threshold, 0.5-second confirmation,
  and 0.4-second open-eye recovery.
- Head-turn / pitch distraction logic with faster temporal transitions.
- Existing phone-object detection, alert engine, telemetry, and experimental
  rPPG components as present in the source commit.

## Out of scope

- Thermal-camera capture or radiometric temperature processing.
- Thermal-specific face, eye, or facial-landmark models.
- RGB/thermal frame alignment and sensor-fusion logic.
- Claims of clinically validated PERCLOS or automotive-qualified detection.

The OV9281 plus 850 nm illuminator mentioned in the Pi validation guide is a
near-infrared (NIR) setup, not a thermal camera. NIR behaviour must be
validated separately from visible-light RGB, and neither should be described
as thermal imaging.

## Change policy

Treat this branch as the reference snapshot. Do not add thermal-camera code to
this branch. Start thermal development from a separate feature branch and
preserve this baseline unchanged for comparison and rollback.

The branch name is a repository convention; it is not a GitHub-enforced
read-only branch-protection rule. The project remains a research/demo
prototype, not an automotive-qualified safety system. The focused unit tests
do not establish camera-level accuracy. Validate with separately labelled
recordings from multiple people, lighting conditions, camera placements, and
eyewear types before relying on any detector.
