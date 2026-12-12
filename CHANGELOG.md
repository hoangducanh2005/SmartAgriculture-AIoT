# Changelog

## [Unreleased]

### Added — P2 training code (2026-12-12, training not run yet)
- `configs/cv.yaml`: `model`, `preprocess`, `augment`, `train` sections (PRD §3 defaults: AdamW lr 3e-4, weight decay 0.01, batch 32, ≤ 15 epochs, early stopping patience 4 on val macro F1; no sweep).
- `src/cv/preprocess.py` (one preprocessing for train/eval/API: RGB → letterbox 224 with mean-colour padding → ImageNet normalisation; train-only flips, ±10° rotation, brightness 0.1), `src/cv/model.py` (MobileNetV3-Small, 2 logits; checkpoint = state_dict + JSON-safe meta, loaded with `weights_only=True`), `src/cv/metrics.py` (confusion matrix, accuracy, per-class P/R/F1, macro F1), `src/cv/data.py` (manifest dataset), `src/cv/train.py` (reads train/val only; weighted CE from train counts; `--smoke`; refuses CUDA→CPU fallback).
- Verified: smoke on the real manifest with ImageNet weights (`mobilenet_v3_small-047dcff4.pth`, hash checked) on CPU → batch [32,3,224,224], loss 0.707, grads finite, val logits [32,2]; class weights 0.7985 / 1.3375 (train 2,583 H / 1,542 S).
- Not done: GPU smoke and training. `reports/env` is still FAIL (machine not rebooted: loaded NVIDIA module 580.178.04 ≠ userspace 580.196.07).

### Tests
- `.venv/bin/python -m pytest -q` → 45 passed (adds metrics vs hand computation, preprocessing/letterbox, checkpoint round-trip, CPU end-to-end training on synthetic data with an unreadable test row, CUDA-fallback refusal).

### Changed — P0 new CV direction & repo cleanup (2026-12-12)
- Direction replaced: PlantDoc + YOLO detection → AGM-HS binary classification (`healthy`/`stressed`) with MobileNetV3-Small (README.md, RULES.md, docs/PRD.md, docs/DEVELOPMENT-PLAN.md).
- Docs moved to the paths their links expect (`git mv`): `docs/README.md` → `README.md`, `docs/RULES.md` → `RULES.md`, `docs/docs/{PRD,DEVELOPMENT-PLAN}.md` → `docs/`. AGENTS.md read order and phase rules updated to the new docs.
- Removed PlantDoc/YOLO legacy: `cv/README.md`, `cv/requirements*.txt`, `cv/scripts/{audit_dataset,make_raw_manifest,plantdoc_annotations}.py`, their tests and `conftest.py`, `datasets/README.md`, `datasets/manifests/plantdoc.*`, `experiments/env/` (old report listed ultralytics). Git history kept.
- Kept and moved: `cv/scripts/image_checks.py` → `src/cv/image_checks.py` (decode check, pHash/dHash), `cv/scripts/check_env.py` → `src/cv/check_env.py` (new module list, output `reports/env/`, records the CUDA init error text). Tests moved to `tests/`.
- Environment: `requirements.txt` (direct deps, pinned) + `requirements-lock.txt` (`uv pip compile`); project venv synced to it (removed ultralytics, opencv-python, polars, pandas; added pyarrow, huggingface_hub, fastapi, uvicorn, python-multipart). `pytest.ini`, `configs/cv.yaml`, `src/cv/config.py`.
- `.gitignore`: `data/*` except `data/manifests/`, `artifacts/`, `reports/cv/previews/`; legacy `datasets/` stays ignored (PlantDoc raw ~1 GB still on disk, not deleted without approval).
- `reports/env/environment-report.{md,json}`: **FAIL** — all 13 packages import (torch 2.14.1+cu130), but `torch.cuda.is_available()` is False (Error 804). Loaded NVIDIA kernel module 580.178.04 ≠ installed userspace 580.196.07; needs a reboot before P2.

### Added — P1 AGM-HS dataset (2026-12-12)
- `src/cv/download.py`: fetches only the parquet + dataset card of `deep-plants/AGM_HS` @ `94e3b17fbb208692c365373774135f9ee210b1ea`; sha256 `7a16d392…` verified; refuses to overwrite a modified raw file. Provenance: `data/manifests/agm_hs.provenance.json`. Card license field is `cc` with an empty Licensing section.
- `src/cv/prepare.py`: audit, exclusions with reasons, grouping, stratified group split, export of original bytes, manifest validation, report. Runs in ~5 s; a rerun gives a byte-identical manifest.
- Measured on the real data: 6,127 rows = card (3,798 healthy / 2,329 stressed, 14 crop types); all decode, JPEG RGB 120×120; 205 pixel-identical groups, all within one source photo, 235 extra copies excluded, no label conflicts; 1 pHash-0 pair across two source photos with different crop_type (y2/m1b), grouped together.
- Image filenames encode the source (`MLZ1_<id>_<id>_MLZ1_C<n>_L<n>_T<n>_Tr<n>_<unix-time>_<patch>.jpg`, meaning inferred): 2,178 source photos whose patches never mix labels, 1,239 tray positions. Groups = tray position ∪ pHash ≤ 4 → 1,238 groups (max 28 images).
- Split (seed 42, 70/15/15 stratified on label × crop_type): train 4,125 (2,583 H / 1,542 S), val 889 (577 / 312), test 878 (574 / 304). Manifest `data/manifests/agm_hs.csv` (5,892 rows) — all 10 validation checks PASS. Report `reports/cv/data-audit.md`, `data-stats.json`, `excluded.csv`, `near-duplicates.csv`.

### Tests
- `.venv/bin/python -m pytest -q` → 34 passed (synthetic data only: split determinism/ratios, exclusion reasons, tray + near-dup grouping, leakage detection, unknown label / unmatched filename / tampered raw rejection, offline download verification, config validation).

## [legacy] PlantDoc/YOLO direction — superseded 2026-12-12, files removed in P0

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
