# SmartAgriculture-AIoT

Hệ thống giám sát và chăm sóc cây cà chua thông minh bằng Computer Vision và IoT. Camera ghi nhận hình ảnh; AI phát hiện dấu hiệu bệnh trên lá; cảm biến theo dõi môi trường; website hiển thị lịch sử và điều khiển tưới an toàn.

**Trạng thái:** P1 đang thực hiện – P1.1 (môi trường), P1.2 (raw PlantDoc + provenance), P1.3 (data audit, xem [report](experiments/data-audit/report.md)) đã xong; chưa có class map được duyệt, chưa có kết quả training. Xem [CHANGELOG](CHANGELOG.md).

## Start here

1. [AGENTS.md](AGENTS.md) – quy tắc cho coding agent.
2. [PRD](docs/PRD.md) – phạm vi và yêu cầu sản phẩm.
3. [Development Plan](docs/DEVELOPMENT-PLAN.md) – task, checkpoint và nghiệm thu.
4. [CV Pipeline](docs/CV-PIPELINE.md) – thực hiện Phase 1 trước.
5. [Architecture](docs/ARCHITECTURE.md), [API Contracts](docs/API-CONTRACTS.md), [Data Schema](docs/DATA-SCHEMA.md) – hợp đồng tích hợp cho các phase sau.
6. [Changelog](CHANGELOG.md).

## Stack dự kiến

Python 3.11 (dev env đã xác minh: 3.11.17 + torch 2.14.1+cu130 trên RTX 4050; xem [cv/README.md](cv/README.md)), Ultralytics YOLO11n, PlantDoc Detection, ESP32 + ESP32-CAM, MQTT, FastAPI, PostgreSQL, React. Inference ban đầu trên laptop; ONNX là tối ưu tùy chọn sau khi baseline được xác nhận.

## Cấu trúc đích (chưa phải tất cả thư mục đã tồn tại)

```text
SmartAgriculture-AIoT/
├── AGENTS.md
├── CHANGELOG.md
├── README.md
├── docs/
├── cv/{scripts,configs,tests}/
├── datasets/{raw,processed}/
├── models/
├── experiments/
├── firmware/{controller,camera}/
├── backend/
└── frontend/
```

## Bắt đầu với coding agent

> Đọc AGENTS.md, docs/PRD.md, docs/DEVELOPMENT-PLAN.md và docs/CV-PIPELINE.md. Chỉ triển khai P1 (Project setup + Data Audit + Data Preparation). Kiểm tra môi trường GPU, tải đúng PlantDoc Detection, ghi provenance và báo cáo thống kê thực tế, kiểm tra annotation và leakage, đề xuất class map có căn cứ. Không train model chính thức, không phát triển IoT/backend/frontend trước khi checkpoint C1 được duyệt. Chạy test và cập nhật CHANGELOG.md; báo cáo rõ điều chưa thực hiện.

Không commit dữ liệu ảnh, weights, secrets hay kết quả chạy dung lượng lớn. Tuân thủ điều kiện sử dụng PlantDoc và giấy phép Ultralytics trước khi phân phối hoặc thương mại hóa.
