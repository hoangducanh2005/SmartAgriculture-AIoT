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

### Added — P1.3 Data audit (2026-12-05)
- `cv/scripts/plantdoc_annotations.py` (CSV/VOC parsing, safe XML, reconciliation, box validation), `cv/scripts/image_checks.py` (full decode, EXIF, sha256, pHash/dHash), `cv/scripts/audit_dataset.py` (orchestration, report, previews). Read-only; every file read is checked against the P1.2 manifest sha256 (5,198 files verified).
- `experiments/data-audit/{report.md, stats.json, issues.csv, images.csv, near-duplicates.csv}` generated from snapshot `4730a233`, seed 42, runtime ~54 s. `previews/` (27 contact sheets) generated but git-ignored (derived dataset images).
- `experiments/data-audit/visual-review.md`: agent visual inspection of 88 preview tiles (not an expert review).
- Measured findings: 2,603 images all decode (TRAIN 2,364 / TEST 239); CSV↔XML identical for 2,341 TRAIN / 236 TEST images; CSV `filename` column follows the XML `<filename>` field, producing 3 orphan CSV names and 1 CSV/XML conflict (`Early-blight.jpg`); 35 blocker / 133 warning / 166 info findings; 11 exact-duplicate image groups across TRAIN/TEST plus further pHash-0 cross-split pairs; 31 pHash-0 pairs carry different labels (incl. tomato vs potato, early vs late blight); 24 images in TRAIN+TEST have EXIF rotation with labels in the stored frame, 5 with labels in the rotated frame; 9 raw tomato labels, every one with < 20 TEST images; `Tomato two spotted spider mites leaf` has 2 TRAIN images (one collage, duplicated) and 0 TEST.
- `docs/CV-PIPELINE.md` §3: added the new modules and audit outputs to the P1 contract list; `.gitignore`: audit previews.

### Tests
- `cv/tests/` (synthetic fixtures only): 64 passed (`.venv/bin/python -m pytest cv/tests -v`), incl. an end-to-end audit on a synthetic dataset with planted defects and a raw-tamper abort test.

### Not yet done
- P1.4 class map (needs owner decision on the findings above), P1.5 conversion, P1.6 dataset validation. C1 not reached.
- Only part of the preview sheets was visually reviewed; species/disease observations in `visual-review.md` are unconfirmed.

## [0.1.0] — 2026-12-05

### Added
- Initial documentation bundle: PRD, development roadmap, CV pipeline, architecture, API contracts, data schema, AGENTS.md and README.
- Proposed CV-first scope: tomato leaf disease detection with YOLO11n and PlantDoc Detection; class mapping pending data audit.
- Draft integration contracts and fail-safe irrigation design; target-domain evaluation plan.

### Not yet implemented / validated
- No application code, firmware, database migrations, dataset conversion, training, inference, or real-device tests completed.
- No observed dataset counts or measured model performance. Hardware details and safety settings require bench validation.
- Next: P1 project setup and actual dataset audit; checkpoint C1 before official training.
