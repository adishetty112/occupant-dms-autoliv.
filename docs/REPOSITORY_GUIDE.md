# Repository Guide

## Purpose

This repository contains a research and demonstration implementation of an
occupant detection and driver monitoring system. It is not an automotive-
qualified or production safety system.

## Directory map

| Path | Responsibility | Notes |
|---|---|---|
| `.github/workflows/` | Automated checks | Workflows are branch-scoped; inspect their triggers before assuming they validate every branch. |
| `config/` | Runtime configuration | Keep thresholds and hardware settings out of source code where practical. |
| `data/` | Dataset workspace | Raw and processed datasets are local artifacts and are generally excluded from Git. |
| `demo/` | Recorded demonstration media | Keep private recordings out of public Git history. |
| `docs/` | Project documentation | Architecture, validation procedures, capability limits and status. |
| `logs/` | Runtime logs and evaluation output | Generated output; do not commit personal or sensitive recordings. |
| `models/` | Downloaded or trained model weights | Most weights are intentionally gitignored; document provenance and checksums. |
| `notebooks/` | Research notes and experiments | Keep reproducible scripts in `tools/` or application code in `src/`. |
| `src/alerts/` | Alert processing | Alert conditions and escalation logic. |
| `src/communication/` | External safety-board communication | Hardware output should remain disabled unless explicitly configured and tested. |
| `src/driver/` | RGB driver monitoring | Face attributes, eye state, head pose and temporal conditions. |
| `src/occupant/` | Visible occupant detection | Person and supported animal detection. |
| `src/telemetry/` | Telemetry logging | Structured runtime records. |
| `src/thermal/` | Thermal input and inference | Keep thermal sensor contracts separate from RGB face/eye logic. |
| `src/vitals/` | Experimental vital estimates | rPPG results are research estimates, not medical measurements. |
| `tests/` | Automated tests | Unit and contract tests; hardware acceptance still requires physical devices. |
| `tools/` | Developer utilities | Data capture, training, evaluation, calibration and demo launchers. |

## Branch responsibilities

The repository currently has multiple independent development lines. Do not
merge them merely to make the branch list shorter.

- `main`: default branch. Treat as the published integration baseline until
  a reviewed pull request is merged.
- `baseline/normal-camera-v1`: preserved normal-camera reference.
- `audit/driver-monitoring-fixes`: driver-monitoring timing, eye-state and
  alert-condition improvements.
- `feature/thermal-camera`: thermal experiments and associated RGB changes.
- `chore/repository-organization`: documentation and navigation cleanup based
  on `feature/thermal-camera`; this branch does not replace the other branches.

Before integrating code, compare the candidate branch with its intended base,
run its tests, inspect the resulting diff, and preserve the source branch.

## Data and model preservation policy

1. Do not delete or force-add ignored files as part of routine cleanup.
2. Keep raw datasets, private video, generated logs and large model weights
   outside normal source commits unless there is a reviewed storage plan.
3. Record dataset source, consent status, split method, model provenance and
   checksums in documentation where applicable.
4. Keep a separate backup of local-only data before changing ignore rules,
   moving files, or switching branches.
5. A Git branch preserves tracked Git history; it does not back up ignored,
   untracked or local-only files.

## Safe contribution workflow

1. Start from the branch that owns the feature being changed.
2. Create a dedicated branch; do not work directly on `main`.
3. Keep file moves separate from behavior changes.
4. Update imports, scripts, tests and documentation together when a path must
   change.
5. Run the relevant unit tests and compile checks.
6. Review `git diff --stat`, `git diff --check`, and the complete diff.
7. Open a pull request. Do not merge until the owner has reviewed it.

## Validation language

Use precise status labels:

- **Implemented**: source code exists.
- **Unit-tested**: automated tests cover the behavior.
- **Hardware-tested**: tested on the named physical hardware.
- **Dataset-evaluated**: evaluated on a documented, separated dataset.
- **Safety-qualified**: only use this term if formal applicable qualification
  evidence exists.

Do not describe a feature as validated merely because its module imports or
its demo launches.
