# Changelog

## [Unreleased]

### Added — P5 model published on GitHub Release (2026-12-29)
- Owner decision: the trained ONNX model is public. Release `model-agm-hs-mobilenetv3-small-v1` holds `model.onnx` (6,362,600 bytes, sha256 `3c83d6c6…`, the file that passed the parity check) and `model.onnx.json`, with AGM-HS attribution, citation and the note that the dataset card's `cc` license names no variant. `best.pt` is not published.
- `src/cv/fetch_model.py` (stdlib only): downloads the files listed in `configs/cv.yaml` `model.release`, writes to a temporary name, moves into place only when the sha256 matches the pinned value, keeps a matching file, refuses to overwrite a different one without `--force`. `tests/test_fetch_model.py` (file:// URLs, no network). `docs/PI4.md`: step 3 uses `fetch_model` (scp kept as fallback), environment setup moved to step 2.
- pytest (laptop): 92 passed.

### Added — P5 Raspberry Pi 4 preparation (2026-12-29, not yet run on a Pi)
- `src/cv/preprocess_np.py`: torch-free preprocessing (one `letterbox` for both paths; `preprocess.py` re-exports it). `src/cv/predict.py`: `TorchEngine` (best.pt) / `OnnxEngine` (model.onnx, ONNX Runtime CPU, sha256 check against `model.onnx.json`); torch imported only by `TorchEngine`; backend from `inference.backend`, env `SMARTAGRI_INFERENCE_BACKEND` or `--backend`. `configs/cv.yaml`: `backend: torch`, `onnx_threads: 0`.
- `src/cv/export_onnx.py`: static [1,3,224,224] → logits, opset 18 (torch dynamo exporter), `onnx.checker`; parity PyTorch vs ONNX Runtime on CPU over val+test (1,767 images): **PASS**, 0 class disagreements, max prob diff 1.12e-5, input arrays identical (diff 0). Writes `reports/cv/pi/onnx-parity.json` and `onnx_reference_test.csv` (ONNX CPU probabilities, the Pi reference). Fixed in the same change: interleaving torch and ONNX Runtime per image oversubscribed the CPU (6 min 15 s, 92 CPU-min) → sequential passes (22 s).
- Found while building the reference: P3 predictions (GPU) differ from CPU float32 by up to 7.4e-3 in probability (TF32 convolutions on the RTX 4050), with 0 class flips on 878 test images; the Pi is therefore compared with the CPU ONNX reference.
- `src/cv/benchmark.py` (torch-free): full test split through `Predictor.predict_bytes`, agreement vs the ONNX reference (tolerance 1e-3) and class flips vs P3, batch-1 latency on 120×120 test JPEGs and on 800×600 upscaled JPEGs (camera-size decode), Pi model / CPU temperature / `vcgencmd get_throttled`. Laptop i7-13620H, ONNX Runtime 1.32.0: PASS, max diff 5.0e-5, 0 flips; median 2.26 ms (120×120), 6.30 ms (800×600) — `reports/cv/pi/benchmark-x86_64.json`. PyTorch CPU on the same path: median 4.77 ms (120×120).
- `requirements-pi.txt` (no torch; every binary package has an aarch64 wheel for cp311 and cp313 on PyPI, checked). `requirements.txt` / lock: + onnx 1.24.0, onnxscript 0.7.2, onnxruntime 1.32.0 (lock otherwise unchanged).
- Pi-environment simulation on the laptop (fresh Python 3.11 venv from `requirements-pi.txt`, torch not importable): pytest 45 passed / 8 skipped (torch-only), benchmark PASS, API with `SMARTAGRI_INFERENCE_BACKEND=onnx` + mock device 8/8 HTTP 200 (same classes/confidences as the PyTorch run in P4), 0 HTTP 500; `docs/PI4.md` steps 4 (download + prepare → manifest byte-identical) verified.
- Tests: torch-dependent modules use `pytest.importorskip("torch")`; IoT rule tests moved to `tests/test_iot_rules.py`; new `tests/test_onnx.py`. Laptop: 87 passed.
- `docs/PI4.md`: Pi setup, model copy (scp), tests, benchmark, API, optional systemd unit (untested).
- Not done: anything on a real Raspberry Pi (install, tests, latency, thermal behaviour).

### Firmware — shared AIoTConfig module (2026-12-18)

- Moved Wi-Fi setup into `firmware/lib/AIoTConfig` and added typed device settings with validation, a phone form and NVS storage.
- The `cloudinary` build now reads MQTT, Cloudinary and device IDs from the setup page instead of `.env` and `secrets.h`. Existing boards must enter them once. The other three builds keep their headers.
- Built all four camera variants and a sample ESP32 node. Four native C++ tests and six Python tests passed. The setup page, NVS settings, Cloudinary upload and MQTT over TLS were then verified on a board.

### ESP32-CAM — capture fixes (2026-12-18)

- Capture now runs before Wi-Fi. TLS left no contiguous 32 KB block for the camera driver, which failed with `0xffffffff`.
- The camera reads frames for 3 seconds before keeping one, so exposure and white balance settle. Earlier photos were dark green.
- Photos were not uploaded when NTP was blocked. The clock now falls back to an HTTPS `Date` header and no longer gates uploads. Not yet verified on a board.
- The `cloudinary` build uploads before connecting to MQTT, so only one TLS session is open. A retained disable command now applies from the next wake.
- Added `firmware/README.md` with step-by-step setup.

### ESP32-CAM — cleanup (2026-12-19)

- Removed the raw JPEG API builds (`esp32cam`, `lan-test`, `lan-spi`), their scripts and `secrets.h`. `cloudinary` is the only and default build.

### Broker — personal computer setup (2026-12-19)

- Added `broker/setup-lan.ps1`, which creates a reusable CA, an IP certificate and accounts, then publishes TLS on 8883. The default compose file still listens on localhost only. Tested in an isolated copy.

### ESP32-CAM — Wi-Fi setup (2026-12-18)

- Added a password-protected WiFiManager 2.0.17 portal on startup and storage for five networks in NVS. Timer wakes skip the portal. MQTT and upload settings remain separate.
- Built `cloudinary` and compiled the two application sources for `esp32cam`, `lan-test` and `lan-spi`. Five Python tests and both native C++ tests passed. Switching between two networks was simulated. On-board provisioning and reconnects still require a hardware test.

### ESP32-CAM — Cloudinary (2026-12-17)

- Added the `cloudinary` SPI build with an isolated SD queue, unsigned HTTPS multipart upload and mapping from `secure_url` to the existing MQTT `imageUrl`. The camera and Postman helper read the same upload settings from `firmware/esp32cam/.env`.
- Verified a build with fixture settings, three configuration tests, native multipart and response validation, and six Postman assertions against a loopback HTTPS mock. Live Cloudinary and on-board upload verification require a configured cloud and unsigned preset.

### Added — P4 inference API & IoT demo (2026-12-18)
- `src/cv/predict.py`: `Predictor` (checkpoint loaded once; JPEG/PNG only, decompression guard, EXIF orientation, normalised ROI per plant, quality rejection of blank/dark/overexposed/too-small crops, the checkpoint's own preprocessing, threshold → `uncertain`/`unknown`) + CLI. `configs/cv.yaml` `inference`: device, upload/pixel limits, ROI, quality heuristics.
- `backend/`: FastAPI app (`/api/cv/predict`, `/api/cv/history`, `/api/cv/image/{id}`, `/api/sensors`, `/api/plants`, `/api/plants/{id}/status`, `/api/health`, dashboard at `/`), `iot_rules.py` (PRD §4 table; `irrigation_advice` takes no CV input), in-memory `store.py`, `mock_device.py` (simulated ESP32 + ESP32-CAM; device-local watering rule). Optional `X-API-Key` via `SMARTAGRI_API_KEY`. No pump endpoint. `configs/iot.yaml` (soil threshold 30 % is a placeholder to calibrate).
- `frontend/index.html`: dashboard (latest image, class, confidence, time, sensors, sensor-rule watering, alert with icon + label, history, demo upload); 5 s polling; data written via `textContent`.
- `docs/API.md`: endpoint/payload/error contract, alert codes, firmware guidance (not hardware-tested).
- Live run (uvicorn on 127.0.0.1, model on CPU i7-13620H, AGM-HS test images): mock device 20 cycles → 20/20 HTTP 200, predict HTTP median 26.0 ms / p95 33.9 ms; dry-soil run → `watering_by_sensor_rule=true` for both healthy and stressed predictions, alerts `dry_soil`/`stress_dry_soil`; load test 200 uploads at concurrency 4 → 200/200 OK, median 105.8 ms, p95 122.6 ms, 37.1 req/s; curl: GIF 415, mislabelled GIF 415, junk 415, black 400, 6 MB 413, missing image 400, soil 150 % 422; 0 HTTP 500 in the server log.
- Not done: ESP32/ESP32-CAM firmware and any real-hardware test; persistent history (no database); TLS.

### Tests
- `.venv/bin/python -m pytest -q` → 78 passed (adds API success/uncertain paths, 8 bad-image cases, missing image / bad plant_id / 413, API key, sensor validation, irrigation invariant to CV, no actuator references in `src/cv`, PRD decision table, staleness, ROI, and the real checkpoint giving the same class as P3 on 20 confident test images).

### Added — P3 evaluation & figures (2026-12-12)
- `src/cv/evaluate.py`: refuses a checkpoint whose classes/preprocessing differ from the config or whose manifest sha256 differs; scores val and test once; confidence-threshold table on VAL; test at the fixed threshold; test accuracy per crop_type; batch-1 latency (JPEG decode + preprocessing + forward + softmax) on GPU and CPU. `configs/cv.yaml`: `inference.confidence_threshold: 0.6` (PRD default, unchanged).
- `src/cv/figures.py`: 6 PNGs + `reports/cv/figures/README.md` (tables behind every figure), re-renderable from saved results. Palette checked with the dataviz validator (light, all pairs: PASS).
- **Test** (878 images, never used before): accuracy 0.8599, macro F1 0.8495, macro P/R 0.8427/0.8604; healthy P/R/F1 0.922/0.859/0.889, stressed P/R/F1 0.764/0.862/0.810; confusion matrix [[493, 81], [42, 262]]. Val (selection set) was 0.8898 / 0.8810.
- Errors: 123 (81 healthy→stressed, 42 stressed→healthy); 42 errors have confidence ≥ 0.9. Lowest crop accuracy: m1b 0.625 (n=16), zx1 0.702 (n=131; 32 of 77 healthy predicted stressed).
- Threshold 0.6: val keeps 95.5% (accuracy 0.899 on kept); test keeps 95.2% (42 `unknown`, accuracy 0.874 on kept).
- Latency (n=200, warmup 20, 10 threads): RTX 4050 Laptop median 6.72 ms / p95 7.49 ms; i7-13620H CPU median 9.54 ms / p95 10.29 ms. A first run measured GPU median 8.20 / p95 16.81 ms, so p95 varies between runs.
- Not done: ESP32-CAM images (none available) — deployment domain not validated.

### Tests
- `.venv/bin/python -m pytest -q` → 49 passed (adds threshold table, per-crop accuracy, end-to-end evaluate + figures on synthetic data, refusal on a changed manifest).

### Added — P2 training (2026-12-12)
- `configs/cv.yaml`: `model`, `preprocess`, `augment`, `train` sections (PRD §3 defaults: AdamW lr 3e-4, weight decay 0.01, batch 32, ≤ 15 epochs, early stopping patience 4 on val macro F1; no sweep).
- `src/cv/preprocess.py` (one preprocessing for train/eval/API: RGB → letterbox 224 with mean-colour padding → ImageNet normalisation; train-only flips, ±10° rotation, brightness 0.1), `src/cv/model.py` (MobileNetV3-Small, 2 logits; checkpoint = state_dict + JSON-safe meta, loaded with `weights_only=True`), `src/cv/metrics.py` (confusion matrix, accuracy, per-class P/R/F1, macro F1), `src/cv/data.py` (manifest dataset), `src/cv/train.py` (reads train/val only; weighted CE from train counts; `--smoke`; refuses CUDA→CPU fallback).
- Verified: smoke on the real manifest with ImageNet weights (`mobilenet_v3_small-047dcff4.pth`, hash checked) on CPU → batch [32,3,224,224], loss 0.707, grads finite, val logits [32,2]; class weights 0.7985 / 1.3375 (train 2,583 H / 1,542 S).
- After reboot: `reports/env` **PASS** (NVIDIA 580.196.07, CUDA smoke matmul/conv2d vs CPU OK). GPU smoke OK: loss 0.709, peak 530 MiB.
- Training run (RTX 4050 Laptop, 68 s, peak 542 MiB): early stop after 8/15 epochs, best epoch 4 by val macro F1. **Val** (889 images, used for checkpoint selection, so optimistic): accuracy 0.8898, macro F1 0.8810, healthy P/R/F1 0.933/0.894/0.913, stressed P/R/F1 0.818/0.881/0.849, confusion matrix [[516, 61], [37, 275]]. From epoch 3 on, val macro F1 moves between 0.831 and 0.881 while train accuracy rises to 0.959.
- Checkpoint `artifacts/agm-hs-mobilenetv3-small-v1/best.pt` (gitignored, sha256 `ee7e2d8c…`) + `meta.json`, `config.yaml`, `train_log.csv`; committed copies `reports/cv/training/{train_log.csv,training-summary.json}`.
- Verified: reloading `best.pt` and re-scoring val gives the same confusion matrix on GPU and CPU; a second run with the same config gives bit-identical weights (all 244 tensors) and identical per-epoch metrics.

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
