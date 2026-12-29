# Smart Agriculture - AIoT

Hệ thống chăm sóc cây trồng thông minh: ESP32 đo độ ẩm đất, nhiệt độ, độ ẩm không khí; bơm tưới theo ngưỡng hoặc lệnh web; ESP32-CAM chụp ảnh top-down để AI giám sát biểu hiện stress của cây.

## CV MVP
- Bài toán: Multi-crop Visual Plant Stress Classification (binary image classification).
- Dataset: [AGM-HS](https://huggingface.co/datasets/deep-plants/AGM_HS), 6.127 ảnh RGB 120 x 120, 14 nhóm cây trồng; `healthy` / `stressed`.
- Model: MobileNetV3-Small pretrained ImageNet, PyTorch/torchvision, input 224 x 224; train RTX 4050, inference laptop.
- Camera nhìn từ trên xuống; phân loại ROI vùng tán lá, không định vị từng lá hay chẩn đoán nguyên nhân stress. CV hỗ trợ cảnh báo; bơm vẫn do cảm biến và quy tắc an toàn điều khiển.
- Raspberry Pi 4 là tùy chọn sau khi MVP chạy được.

## Tài liệu
- [PRD](docs/PRD.md): phạm vi, dữ liệu, model, API, nghiệm thu.
- [Development Plan](docs/DEVELOPMENT-PLAN.md): các phase và deliverables.
- [Rules](RULES.md): quy tắc triển khai.
- [Cài đặt ESP32-CAM, Cloudinary và MQTT](firmware/README.md): cài đặt và chạy từng bước.
- [Chi tiết firmware ESP32-CAM](firmware/esp32cam/README.md): cấu trúc mã nguồn, hàng đợi trên thẻ, thử bằng Postman và kiểm tra.
- [API contract](docs/API.md): endpoint, payload, mã lỗi, bảng cảnh báo, gợi ý firmware.
- [Raspberry Pi 4](docs/PI4.md): cài đặt, test, benchmark, chạy API trên Pi (ONNX Runtime).

## Trạng thái

| Phase | Trạng thái |
|---|---|
| P0 dọn repo, môi trường | Xong. Env report **PASS** (CUDA, RTX 4050) — `reports/env/` |
| P1 dataset AGM-HS | Xong: 5.892 ảnh sau dedup, split 4.125 / 889 / 878 — [audit](reports/cv/data-audit.md) |
| P2 train | Xong: best epoch 4/8 (early stop), val macro F1 0,881, acc 0,890 — [training-summary](reports/cv/training/training-summary.json) |
| P3 evaluate | AGM-HS test xong: **acc 0,860, macro F1 0,850** — [biểu đồ + bảng số](reports/cv/figures/README.md). Ảnh ESP32-CAM thật: **chưa có**, chưa kiểm chứng domain camera |
| P4 API + IoT | Xong ở mức demo: FastAPI + dashboard + mock ESP32/ESP32-CAM ([API](docs/API.md)). Firmware ESP32-CAM của nhóm gửi ảnh qua Cloudinary + MQTT ([firmware/README.md](firmware/README.md)); backend chưa nhận link ảnh từ MQTT nên camera thật chưa nối được vào CV API |
| P5 Raspberry Pi 4 | Phần laptop xong: ONNX export, parity PASS, backend ONNX không cần torch, đã kiểm trong venv giả lập Pi. **Chưa chạy trên Pi thật** — làm theo [docs/PI4.md](docs/PI4.md) |

## Cấu trúc
```text
src/cv/              # config, check_env, download, prepare, preprocess(_np), model, metrics, data, train, evaluate, figures, predict, export_onnx, benchmark
backend/             # FastAPI app, iot_rules (bảng quyết định PRD §4), store (RAM), mock_device
frontend/index.html  # dashboard
configs/iot.yaml     # ngưỡng đất (tạm, cần hiệu chuẩn), độ tươi dữ liệu, giới hạn
configs/cv.yaml      # seed, class map, dataset (revision/sha256), split
data/raw/            # bản tải AGM-HS, bất biến (gitignored)
data/processed/      # ảnh xuất từ raw, giữ nguyên bytes (gitignored)
data/manifests/      # manifest split + provenance (commit)
artifacts/           # checkpoints, metadata (gitignored)
reports/env/         # environment report
reports/cv/          # audit dữ liệu, training/, evaluation/ (metrics, predictions), figures/ (PNG + README), previews/ (gitignored)
tests/               # pytest, chỉ dữ liệu synthetic
```
`firmware/esp32cam/` có firmware camera, [broker Mosquitto](broker/README.md) có phân quyền cho camera, cảm biến và backend. Chưa có firmware cho ESP32 cảm biến (hợp đồng HTTP ở [docs/API.md](docs/API.md)). Backend hiện nhận ảnh qua HTTP, chưa nhận link ảnh từ MQTT.

## Chạy dự án
Các lệnh dưới đây đã chạy thật trên máy dev (Ubuntu 24.04, Python 3.11, uv). Chạy từ thư mục gốc repo.
```bash
# Môi trường: torch/torchvision lấy từ index PyTorch cu130 (driver NVIDIA 580.x)
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip sync requirements-lock.txt --index-strategy unsafe-best-match
.venv/bin/python -m src.cv.check_env --require-cuda      # -> reports/env/environment-report.{md,json}

# P1: tải AGM-HS (revision + sha256 pin trong configs/cv.yaml), audit, chia split
.venv/bin/python -m src.cv.download --config configs/cv.yaml   # 2 file: parquet 22 MB + dataset card
.venv/bin/python -m src.cv.prepare --config configs/cv.yaml --clean

# P2: smoke 1 batch train + 1 batch val (không lưu checkpoint), rồi train
.venv/bin/python -m src.cv.train --config configs/cv.yaml --smoke   # GPU, đỉnh ~530 MiB VRAM
.venv/bin/python -m src.cv.train --config configs/cv.yaml           # ~70 s trên RTX 4050 Laptop

# P3: chấm val + test, latency GPU/CPU, vẽ biểu đồ (vẽ lại riêng: python -m src.cv.figures)
.venv/bin/python -m src.cv.evaluate --config configs/cv.yaml

# P4: dự đoán 1 ảnh (CLI), chạy API + dashboard, giả lập thiết bị
.venv/bin/python -m src.cv.predict --config configs/cv.yaml --image path/to/image.jpg
.venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000      # dashboard: http://127.0.0.1:8000
.venv/bin/python -m backend.mock_device --plant-id pot1 --count 20  # terminal khác: cảm biến + ảnh test
.venv/bin/python -m backend.mock_device --plant-id pot3 --count 200 --concurrency 4 --no-sensors  # đo tải

# P5: export ONNX + parity (laptop), benchmark (laptop hoặc Pi), API dùng ONNX Runtime
.venv/bin/python -m src.cv.fetch_model --config configs/cv.yaml   # Pi: tải model.onnx đã công khai + kiểm sha256
.venv/bin/python -m src.cv.export_onnx --config configs/cv.yaml
.venv/bin/python -m src.cv.benchmark --config configs/cv.yaml --backend onnx
SMARTAGRI_INFERENCE_BACKEND=onnx .venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000

# Tests
.venv/bin/python -m pytest -q
```
- `download` chỉ tải parquet + README của dataset ở revision đã pin, kiểm sha256; file raw đã tồn tại mà khác checksum thì dừng, không ghi đè.
- `prepare` đọc `image`, `crop_type`, `label` (không đọc `mask`), loại ảnh trùng pixel (có lý do trong `reports/cv/excluded.csv`), group theo vị trí khay parse từ tên file gốc + ảnh gần trùng (pHash), split 70/15/15 seed 42 theo (label, crop_type). Kết quả: `data/manifests/agm_hs.csv`, `reports/cv/data-audit.md`, `data-stats.json`. Chạy lại cho manifest giống hệt từng byte.
- `train` chỉ đọc split train/val (không đọc test). MobileNetV3-Small ImageNet (torchvision, kiểm hash khi tải), weighted CE, AdamW lr 3e-4, batch 32, ≤ 15 epoch, early stopping 4 theo val macro F1. Kết quả: `artifacts/agm-hs-mobilenetv3-small-v1/{best.pt,meta.json,config.yaml,train_log.csv}` (gitignored) + `reports/cv/training/`. `--device cuda` mà không có CUDA sẽ báo lỗi, không tự chuyển sang CPU.
- `evaluate` kiểm tra checkpoint khớp config (classes, preprocessing) và manifest (sha256), chấm test một lần (không tune), ghi `reports/cv/evaluation/metrics.json`, `predictions_{val,test}.csv` và 6 biểu đồ trong [reports/cv/figures/](reports/cv/figures/README.md); ảnh các ca sai ở `reports/cv/previews/test_errors.jpg` (gitignored).
- API: `POST /api/cv/predict` (multipart `image` JPEG/PNG, `plant_id` tùy chọn) trả `status/class/confidence/probabilities/latency_ms/model_version`; confidence < 0,6 → `uncertain`/`unknown`; ảnh lỗi → 400/413/415. `POST /api/sensors` nhận số liệu ESP32; `GET /api/plants/{id}/status` trả cảm biến, quy tắc tưới (chỉ từ cảm biến) và cảnh báo theo bảng PRD §4. Không có endpoint bơm. Đặt `SMARTAGRI_API_KEY` để bắt buộc header `X-API-Key` cho POST.

## Dataset & license
AGM-HS ([dataset card](https://huggingface.co/datasets/deep-plants/AGM_HS), [paper](https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/html/Sama_A_new_Large_Dataset_and_a_Transfer_Learning_Methodology_for_ICCVW_2023_paper.html), Sama et al., ICCV Workshops 2023). Dataset card chỉ ghi license `cc`, mục Licensing Information để trống, nên điều khoản phân phối lại chưa rõ. Repo không commit ảnh hay ảnh preview. Model ONNX đã huấn luyện được công khai (quyết định của chủ dự án, 2026-12-29) trên [GitHub Release `model-agm-hs-mobilenetv3-small-v1`](https://github.com/hoangducanh2005/SmartAgriculture-AIoT/releases/tag/model-agm-hs-mobilenetv3-small-v1), kèm attribution AGM-HS và lưu ý license; checkpoint PyTorch `best.pt` không được công khai.

## Future Work
Tatsoi Image-Environment: nghiên cứu phân loại triệu chứng vàng lá, héo lá, xoăn lá từ ảnh top-down. Chưa tải dữ liệu, chưa triển khai code/training; không thuộc MVP.
