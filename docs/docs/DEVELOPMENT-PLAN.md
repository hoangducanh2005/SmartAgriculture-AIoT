# Development Plan - AGM-HS MVP

Mục tiêu: hoàn thành một model và một demo tích hợp IoT, ưu tiên kết quả cuối cùng.

| Phase | Task | Deliverable / Done |
|---|---|---|
| P0 | Dọn CV legacy, giữ IoT, kiểm tra Python/CUDA | Repo sạch, environment và config chạy được |
| P1 | Download AGM-HS (hướng dẫn tôi tự làm ), audit, split 2 class | manifest.csv, audit summary, split cố định |
| P2 | Train MobileNetV3-Small | best.pt, class mapping, config, training log |
| P3 | Evaluate test + kiểm thử ESP32-CAM | metrics.json, confusion_matrix.png, latency, demo predictions/failure cases |
| P4 | Inference API + tích hợp IoT/dashboard | Demo end-to-end, smoke test, README lệnh thực tế |
| P5 (optional) | Export và chạy Raspberry Pi 4 | Model export, parity test, latency trên Pi |

- Làm P0-P4 trước. P5 chỉ khi còn thời gian. Không so sánh model, không hyperparameter search, không detection/segmentation.
- P1: không tải OLID I, PlantDoc hay Tatsoi. Không dùng mask AGM-HS. Kiểm tra trùng lặp và giữ test độc lập.
- P2: smoke test một batch trước khi train. P3: dùng best checkpoint từ val, không tune test. Nếu thiếu camera, demo bằng file và ghi rõ chưa xác thực deployment domain.
- P4: tận dụng backend/UI hiện tại; nếu thiếu, tạo demo tối thiểu. Logic tưới theo sensor, CV chỉ cảnh báo.
- Kết thúc: báo cáo ngắn về dataset thực dùng, metrics, checkpoint, lệnh demo, giới hạn và blocker.

Future Work: Tatsoi Image-Environment (deferred, không có task triển khai trong plan hiện tại).
