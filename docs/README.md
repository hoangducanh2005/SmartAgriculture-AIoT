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

## Cấu trúc đề xuất
```text
src/cv/              # prepare, train, evaluate, predict
configs/cv.yaml      # cấu hình model, dataset, ROI
data/               # raw/processed (gitignored)
artifacts/           # checkpoints, metadata (gitignored)
reports/cv/          # metrics, confusion matrix, demo
tests/               # smoke tests
```
Giữ cấu trúc IoT hiện hữu nếu có; không tạo lại firmware/backend/frontend không cần thiết.

## Chạy dự án
CLI dự kiến (agent triển khai và cập nhật theo lệnh đã kiểm thử):
```bash
python -m pip install -r requirements.txt
python -m src.cv.prepare --config configs/cv.yaml
python -m src.cv.train --config configs/cv.yaml
python -m src.cv.evaluate --config configs/cv.yaml
python -m src.cv.predict --config configs/cv.yaml --image path/to/image.jpg
```

## Future Work
Tatsoi Image-Environment: nghiên cứu phân loại triệu chứng vàng lá, héo lá, xoăn lá từ ảnh top-down. Chưa tải dữ liệu, chưa triển khai code/training; không thuộc MVP.
