# P5: chạy inference trên Raspberry Pi 4

Pi chạy model bằng **ONNX Runtime** (`model.onnx`), không cần PyTorch. API, dashboard và luật cảnh báo giống hệt P4: chỉ đổi backend inference.

| Bước | Máy | Trạng thái |
|---|---|---|
| Export `best.pt` → `model.onnx`, kiểm tra parity với PyTorch | laptop | xong: PASS, 1.767 ảnh val+test, 0 ảnh đổi class, sai lệch xác suất ≤ 1,1e-5 ([onnx-parity.json](../reports/cv/pi/onnx-parity.json)) |
| Giả lập môi trường Pi (venv chỉ có `requirements-pi.txt`, không torch) | laptop | xong: 45 test pass / 8 skip (cần torch), benchmark PASS, API + mock device 8/8 OK |
| Cài đặt, test, benchmark, chạy API trên Pi thật | **Pi** | **chưa làm**: các bước dưới đây |

Mốc so sánh trên laptop i7-13620H, ONNX Runtime CPU ([benchmark-x86_64.json](../reports/cv/pi/benchmark-x86_64.json)): ảnh 120×120 median 2,3 ms; ảnh 800×600 median 6,3 ms. Số đo trên Pi phải lấy từ chính Pi.

## 0. Chuẩn bị Pi
- **Raspberry Pi OS 64-bit.** Kiểm tra: `uname -m` phải ra `aarch64`; nếu ra `armv7l` thì là bản 32-bit, ONNX Runtime trên PyPI không có bản cài.
- `python3 --version`: 3.11 (Bookworm) hoặc 3.13 (Trixie) đều được.
- Có `git` và Internet (để tải code, dataset và model). Cần chung mạng LAN với laptop/ESP32-CAM để mở dashboard; SSH chỉ cần nếu dùng phương án copy model dự phòng.
- Nên dùng nguồn 5V 3A và có tản nhiệt. Thiếu điện hoặc quá nóng làm Pi tự giảm xung (throttle) và latency tăng; benchmark có ghi lại `throttled`.

## 1. Lấy code (trên Pi)
```bash
git clone https://github.com/hoangducanh2005/SmartAgriculture-AIoT.git
cd SmartAgriculture-AIoT
```

## 2. Cài môi trường (trên Pi)
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-pi.txt
```

## 3. Tải model (trên Pi)
Model ONNX được công khai trên GitHub Release [`model-agm-hs-mobilenetv3-small-v1`](https://github.com/hoangducanh2005/SmartAgriculture-AIoT/releases/tag/model-agm-hs-mobilenetv3-small-v1). Chạy:
```bash
.venv/bin/python -m src.cv.fetch_model --config configs/cv.yaml     # phải in FETCH: OK
```
Lệnh tải `model.onnx` và `model.onnx.json` vào `artifacts/agm-hs-mobilenetv3-small-v1/`, rồi kiểm sha256 với giá trị ghim trong `configs/cv.yaml` (`model.release.files`). Sai checksum thì không ghi file. Khi chạy, `OnnxEngine` còn kiểm tra thêm một lần nữa với `model.onnx.json`.

Nếu Pi không vào được GitHub, dùng phương án dự phòng là copy từ laptop (chạy trên **laptop**):
```bash
scp artifacts/agm-hs-mobilenetv3-small-v1/model.onnx artifacts/agm-hs-mobilenetv3-small-v1/model.onnx.json \
    <user>@<ip-cua-pi>:~/SmartAgriculture-AIoT/artifacts/agm-hs-mobilenetv3-small-v1/
```

## 4. Tải và chuẩn bị dữ liệu test (trên Pi)
Benchmark cần 878 ảnh test. Pi tự tải dataset (22 MB) và tạo lại manifest. Bước này đồng thời kiểm tra pipeline P1 có tái lập được trên một máy khác hay không:
```bash
.venv/bin/python -m src.cv.download --config configs/cv.yaml
.venv/bin/python -m src.cv.prepare --config configs/cv.yaml --clean --no-previews
git status --short data/manifests/agm_hs.csv   # phải KHÔNG in gì: manifest giống hệt bản đã commit
# bỏ các thay đổi chỉ do timestamp / git hash / phiên bản thư viện:
git checkout -- data/manifests/agm_hs.provenance.json reports/cv/data-audit.md reports/cv/data-stats.json
```

## 5. Chạy test (trên Pi)
```bash
.venv/bin/python -m pytest -q -rs
```
Kỳ vọng: khoảng 45 passed, 8 skipped. Các test bị skip đều là test cần torch.

## 6. Benchmark (trên Pi)
```bash
.venv/bin/python -m src.cv.benchmark --config configs/cv.yaml --backend onnx
```
- Chạy toàn bộ 878 ảnh test qua đúng đường mà API dùng, so với kết quả ONNX tính trên laptop (ngưỡng sai lệch 1e-3). Đo latency cho 300 ảnh 120×120 và 100 ảnh 800×600 (cỡ khung hình ESP32-CAM).
- Kết quả ghi vào `reports/cv/pi/benchmark-raspberry-pi-4.json`, gồm model Pi, nhiệt độ CPU và cờ throttle.

## 7. Chạy API + dashboard trên Pi
```bash
SMARTAGRI_INFERENCE_BACKEND=onnx .venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
- Dashboard: `http://<ip-cua-pi>:8000`. `GET /api/health` phải có `"device": "cpu (onnxruntime ...)"`.
- Thử bằng mock device, chạy từ laptop hoặc ngay trên Pi: `.venv/bin/python -m backend.mock_device --url http://<ip-cua-pi>:8000 --count 20`.
- ESP32-CAM: trong `secrets.h`, đặt `SERVER_HOST` là IP của Pi.
- Nếu muốn bật API key: thêm `SMARTAGRI_API_KEY=<key>` trước lệnh `uvicorn`.

## 8. (Tùy chọn, chưa kiểm thử) Tự chạy khi Pi khởi động
`/etc/systemd/system/smartagri.service` (sửa `User` và đường dẫn cho đúng):
```ini
[Unit]
Description=SmartAgriculture API (ONNX Runtime)
After=network-online.target
Wants=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/SmartAgriculture-AIoT
Environment=SMARTAGRI_INFERENCE_BACKEND=onnx
ExecStart=/home/pi/SmartAgriculture-AIoT/.venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now smartagri && systemctl status smartagri
```

## Gửi lại kết quả
Gửi output của bước 4 (`git status`), bước 5 và bước 6, hoặc commit `reports/cv/pi/benchmark-raspberry-pi-4.json` từ Pi. Khi đó README và CHANGELOG mới được cập nhật số đo trên Pi.
