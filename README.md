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

## Trạng thái

| Phase | Trạng thái |
|---|---|
| P0 dọn repo, môi trường | Xong. Env report **PASS** (CUDA, RTX 4050) — `reports/env/` |
| P1 dataset AGM-HS | Xong: 5.892 ảnh sau dedup, split 4.125 / 889 / 878 — [audit](reports/cv/data-audit.md) |
| P2 train | Xong: best epoch 4/8 (early stop), val macro F1 0,881, acc 0,890 — [training-summary](reports/cv/training/training-summary.json) |
| P3 evaluate | AGM-HS test xong: **acc 0,860, macro F1 0,850** — [biểu đồ + bảng số](reports/cv/figures/README.md). Ảnh ESP32-CAM thật: **chưa có**, chưa kiểm chứng domain camera |
| P4 | Chưa triển khai (`predict`, API) |

## Cấu trúc
```text
src/cv/              # config, check_env, download, prepare, preprocess, model, metrics, data, train, evaluate, figures
configs/cv.yaml      # seed, class map, dataset (revision/sha256), split
data/raw/            # bản tải AGM-HS, bất biến (gitignored)
data/processed/      # ảnh xuất từ raw, giữ nguyên bytes (gitignored)
data/manifests/      # manifest split + provenance (commit)
artifacts/           # checkpoints, metadata (gitignored)
reports/env/         # environment report
reports/cv/          # audit dữ liệu, training/, evaluation/ (metrics, predictions), figures/ (PNG + README), previews/ (gitignored)
tests/               # pytest, chỉ dữ liệu synthetic
```
`firmware/esp32cam/` có firmware camera. [Broker Mosquitto](broker/README.md) có ACL cho camera, cảm biến và backend. Cần nối backend và giao diện để chạy luồng AI đầy đủ.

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

# Tests
.venv/bin/python -m pytest -q
```
- `download` chỉ tải parquet + README của dataset ở revision đã pin, kiểm sha256; file raw đã tồn tại mà khác checksum thì dừng, không ghi đè.
- `prepare` đọc `image`, `crop_type`, `label` (không đọc `mask`), loại ảnh trùng pixel (có lý do trong `reports/cv/excluded.csv`), group theo vị trí khay parse từ tên file gốc + ảnh gần trùng (pHash), split 70/15/15 seed 42 theo (label, crop_type). Kết quả: `data/manifests/agm_hs.csv`, `reports/cv/data-audit.md`, `data-stats.json`. Chạy lại cho manifest giống hệt từng byte.
- `train` chỉ đọc split train/val (không đọc test). MobileNetV3-Small ImageNet (torchvision, kiểm hash khi tải), weighted CE, AdamW lr 3e-4, batch 32, ≤ 15 epoch, early stopping 4 theo val macro F1. Kết quả: `artifacts/agm-hs-mobilenetv3-small-v1/{best.pt,meta.json,config.yaml,train_log.csv}` (gitignored) + `reports/cv/training/`. `--device cuda` mà không có CUDA sẽ báo lỗi, không tự chuyển sang CPU.
- `evaluate` kiểm tra checkpoint khớp config (classes, preprocessing) và manifest (sha256), chấm test một lần (không tune), ghi `reports/cv/evaluation/metrics.json`, `predictions_{val,test}.csv` và 6 biểu đồ trong [reports/cv/figures/](reports/cv/figures/README.md); ảnh các ca sai ở `reports/cv/previews/test_errors.jpg` (gitignored).
- Lệnh P4 (`predict`, API) sẽ được thêm khi đã chạy thật.

## Dataset & license
AGM-HS ([dataset card](https://huggingface.co/datasets/deep-plants/AGM_HS), [paper](https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/html/Sama_A_new_Large_Dataset_and_a_Transfer_Learning_Methodology_for_ICCVW_2023_paper.html), Sama et al., ICCV Workshops 2023). Dataset card chỉ ghi license `cc`, mục Licensing Information để trống, nên điều khoản phân phối lại chưa rõ. Vì vậy repo không commit ảnh, ảnh preview hay weights huấn luyện từ dữ liệu này nếu chưa xác minh.

## Future Work
Tatsoi Image-Environment: nghiên cứu phân loại triệu chứng vàng lá, héo lá, xoăn lá từ ảnh top-down. Chưa tải dữ liệu, chưa triển khai code/training; không thuộc MVP.
