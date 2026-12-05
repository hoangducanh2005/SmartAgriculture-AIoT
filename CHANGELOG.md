# Changelog

## [Unreleased]

### Added — P1.1 Project setup & environment (2026-12-05)
- `.gitignore`: venv, secrets, `datasets/raw/`, `datasets/processed/`, weights (`*.pt`, `*.onnx`, `weights/`, `models/*`), training runs.
- `cv/requirements-torch.txt` (torch 2.14.1 / torchvision 0.29.1 from PyTorch `cu130` index), `cv/requirements.txt` (direct deps), `cv/requirements-lock.txt` (`uv pip freeze`, 64 packages; dry-run resolve in a fresh venv succeeded).
- `cv/scripts/check_env.py`: env report + CUDA smoke (matmul, conv2d fwd/bwd vs CPU); `--require-cuda` fails instead of silent CPU fallback.
- `experiments/env/environment-report.{json,md}`: **PASS** — Python 3.11.17, torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, ultralytics 8.4.227, RTX 4050 Laptop GPU (cc 8.9, 5.64 GiB visible), driver 580.178.04.
- `cv/README.md`: reproducible setup commands.

### Added — P1.2 PlantDoc raw snapshot & provenance (2026-12-05)
- Cloned PlantDoc Object Detection to `datasets/raw/plantdoc/` (not committed) at `4730a233a555b30ee98e0879c63ad25d82407455`; worktree clean, no LFS pointers. License CC BY 4.0 (`LICENSE.txt` sha256 recorded).
- `cv/scripts/make_raw_manifest.py build|verify`; `datasets/manifests/plantdoc.raw-manifest.json` + `plantdoc.raw-files.csv` (per-file sha256). 5,200 files, 1,009,813,410 bytes, `tree_sha256 5f32e04d…fbe3e0`; `verify` → OK.
- `datasets/README.md`: provenance, attribution, reproduce commands, raw file counts, open observations for P1.3.
- `docs/CV-PIPELINE.md` §3: added `make_raw_manifest.py`, requirement files, manifest and env report paths to the P1 contract list.

### Tests
- `cv/tests/` (synthetic fixtures only): 22 passed (`.venv/bin/python -m pytest cv/tests -v`).

### Not yet done
- P1.3 audit, P1.4 class map, P1.5 conversion, P1.6 dataset validation. No annotation statistics computed yet; raw counts above are file counts only.
- Observed, to be resolved in P1.3: image vs `.xml` file counts differ (TRAIN 2,364 vs 2,356; TEST 239 vs 237); 2,603 image files vs "2,598 data points" in upstream README; 7 TRAIN filenames contain URL query strings.

## [0.1.0] — 2026-12-05

### Added
- Initial documentation bundle: PRD, development roadmap, CV pipeline, architecture, API contracts, data schema, AGENTS.md and README.
- Proposed CV-first scope: tomato leaf disease detection with YOLO11n and PlantDoc Detection; class mapping pending data audit.
- Draft integration contracts and fail-safe irrigation design; target-domain evaluation plan.

### Not yet implemented / validated
- No application code, firmware, database migrations, dataset conversion, training, inference, or real-device tests completed.
- No observed dataset counts or measured model performance. Hardware details and safety settings require bench validation.
- Next: P1 project setup and actual dataset audit; checkpoint C1 before official training.
