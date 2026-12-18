# API contract — CV inference & IoT (P4)

Backend: FastAPI ([backend/app.py](../backend/app.py)), chạy `uvicorn backend.app:app --host 0.0.0.0 --port 8000`.
Model nạp một lần lúc khởi động. Cấu hình: [configs/cv.yaml](../configs/cv.yaml) (`inference`), [configs/iot.yaml](../configs/iot.yaml).

**An toàn:** CV chỉ tạo cảnh báo. API **không có lệnh bơm**. Việc tưới do firmware tự quyết theo ngưỡng cảm biến, cùng với giới hạn thời gian bơm, cooldown và fail-safe của thiết bị. `stressed` là biểu hiện nhìn thấy được, không đồng nghĩa với thiếu nước.

**Xác thực:** nếu biến môi trường `SMARTAGRI_API_KEY` được đặt, mọi request `POST` phải có header `X-API-Key`; thiếu hoặc sai trả 401. Các request `GET` (dashboard) không cần key. Kết nối dùng HTTP thường, chỉ phù hợp mạng LAN.

## POST /api/cv/predict

`multipart/form-data`:

| field | bắt buộc | mô tả |
|---|---|---|
| `image` | có | JPEG hoặc PNG, ≤ `inference.max_upload_bytes` (5.000.000 byte), ≤ `inference.max_pixels` |
| `plant_id` | không | `[A-Za-z0-9_-]{1,32}`; chọn ROI `inference.rois.<plant_id>` nếu có; có `plant_id` thì kết quả và ảnh được lưu cho dashboard |

Xử lý: decode → xoay theo EXIF → cắt ROI (tọa độ chuẩn hóa) → kiểm tra chất lượng → tiền xử lý giống lúc train → softmax → so với ngưỡng `confidence_threshold`.

Response 200 (lấy từ lần chạy demo 2026-12-18):
```json
{
  "status": "ok",
  "class": "healthy",
  "confidence": 0.9979,
  "probabilities": {"healthy": 0.9979, "stressed": 0.0021},
  "latency_ms": 22.84,
  "model_version": "agm-hs-mobilenetv3-small-v1",
  "threshold": 0.6,
  "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
  "plant_id": "pot2",
  "timestamp": "2026-12-18T13:39:40+00:00"
}
```
- Nếu `confidence` (max softmax) < `threshold`: `status = "uncertain"`, `class = "unknown"`, vẫn trả `probabilities`. Softmax không phải xác suất đã hiệu chuẩn.
- `latency_ms` = thời gian decode + ROI + tiền xử lý + model trên server, không gồm mạng.

| HTTP | khi nào (không trả dự đoán) |
|---|---|
| 400 | thiếu `image`; file rỗng; ảnh hỏng/cắt cụt; `plant_id` sai dạng; ROI < 64 px; ảnh gần như đồng màu, quá tối hoặc cháy sáng; quá nhiều pixel; quá 50 cây |
| 401 | sai/thiếu `X-API-Key` (khi có cấu hình key) |
| 413 | upload > `max_upload_bytes` |
| 415 | content type không phải `image/jpeg`/`image/png`, hoặc nội dung thật không phải JPEG/PNG |

## POST /api/sensors

JSON (trường lạ bị từ chối):
```json
{"plant_id": "pot1", "soil_moisture_pct": 41.5, "temperature_c": 28.3, "humidity_pct": 66.0}
```
| field | ràng buộc |
|---|---|
| `plant_id` | `[A-Za-z0-9_-]{1,32}` |
| `soil_moisture_pct` | 0–100, bắt buộc |
| `temperature_c` | −20–60, tùy chọn |
| `humidity_pct` | 0–100, tùy chọn |

Thời điểm nhận được lấy theo đồng hồ server. Response 200: `{"status":"ok","plant_id":…,"received_at":…,"soil_state":"dry|ok"}`. Payload sai trả 422.

## GET /api/plants/{plant_id}/status

```json
{
  "plant_id": "pot2",
  "sensor": {"soil_moisture_pct": 22.7, "temperature_c": 26.9, "humidity_pct": 77.6, "received_at": "...", "age_s": 15.5},
  "irrigation": {"soil_state": "dry", "watering_by_sensor_rule": true, "message": "...", "dry_below_pct": 30.0},
  "cv": { "...kết quả /api/cv/predict mới nhất..." },
  "cv_used_for_alert": true,
  "alert": {"level": "info", "code": "dry_soil", "message": "..."}
}
```
- `irrigation` chỉ tính từ cảm biến; hàm tính không nhận đầu vào CV nào.
- `soil_state = unknown` khi không có số liệu, hoặc số liệu cũ hơn `soil.sensor_max_age_s` (600 s). Khi đó server không đề xuất tưới.
- Kết quả CV cũ hơn `cv.max_age_s` (3600 s) không được dùng để tạo cảnh báo.
- 404 nếu `plant_id` chưa từng gửi dữ liệu.

Mã cảnh báo (PRD §4):

| CV | đất | `code` | `level` |
|---|---|---|---|
| healthy | khô | `dry_soil` | info |
| stressed | khô | `stress_dry_soil` | warning |
| stressed | đủ ẩm | `stress_check_cause` | warning |
| healthy | đủ ẩm | `ok` | none |
| stressed | unknown | `stress_sensor_unknown` | warning |
| healthy | unknown | `sensor_unknown` | info |
| unknown / uncertain | bất kỳ | `cv_uncertain` | info |
| không có CV gần đây | bất kỳ | `no_recent_cv` | info |

`soil.dry_below_pct = 30` chỉ là **giá trị tạm**, cần hiệu chuẩn theo cảm biến và loại đất thật.

## Endpoint khác

| endpoint | mô tả |
|---|---|
| `GET /` | dashboard ([frontend/index.html](../frontend/index.html)), tự làm mới mỗi 5 s |
| `GET /api/health` | model_version, device, ngưỡng, classes, có yêu cầu key không |
| `GET /api/cv/history?plant_id=&limit=` | tối đa 200 kết quả gần nhất, mới nhất trước |
| `GET /api/cv/image/{plant_id}` | ảnh cuối cùng đã phân tích của cây đó |
| `GET /api/plants` | danh sách `plant_id` đã biết |

Lịch sử chỉ lưu trong RAM (mất khi khởi động lại); MVP chưa có database.

## Gợi ý cho firmware (chưa kiểm thử trên phần cứng)

Repo chưa có firmware; mọi kiểm thử đều dùng `python -m backend.mock_device`.
- **ESP32:** `POST /api/sensors` định kỳ (ví dụ 60 s), mỗi chậu một `plant_id`. Tự quyết định tưới theo ngưỡng cục bộ, có giới hạn thời gian bơm, cooldown và fail-safe khi mất kết nối hoặc cảm biến lỗi. Không chờ lệnh từ server.
- **ESP32-CAM:** `POST /api/cv/predict` dạng multipart (`image` = JPEG, `plant_id`) định kỳ (ví dụ 15–30 phút). Gửi header `X-API-Key` nếu server có cấu hình key. Nếu khung hình chứa cả đất hoặc chậu, đặt ROI cho chậu đó trong `inference.rois`.
