# Coding Agent Rules

1. Đọc README.md, docs/PRD.md và docs/DEVELOPMENT-PLAN.md trước khi code. Scope duy nhất: AGM-HS + MobileNetV3-Small, binary classification `healthy`/`stressed`. Tatsoi chỉ là Future Work; không download, code hay train.
2. Ưu tiên P0-P4 hoàn thành end-to-end. P5 optional. Không thêm YOLO, segmentation, model comparison, hyperparameter search hoặc tính năng ngoài PRD.
3. Kiểm tra Git status, cây thư mục và dependency trước khi dọn. Chỉ xóa CV legacy PlantDoc/OLID I, detector/config/script/test/docs không còn dùng; giữ firmware, IoT backend/frontend, license, utility và config dùng chung. Không `git reset --hard`, `git clean -fdx`, xóa hàng loạt ngoài scope hay force push. Không xóa dữ liệu raw ngoài Git nếu chưa được phép.
4. Tái sử dụng môi trường và code phù hợp; Python, PyTorch/torchvision, YAML config, seed cố định, version/revision đã chạy. Không hardcode đường dẫn cá nhân hoặc credentials. Gitignore dataset, checkpoints, cache, env và secrets.
5. Nhất quán class IDs, preprocessing, checkpoint metadata giữa train/eval/API. Không dùng mask, không data leakage, không tune test. Lưu provenance, manifest và kết quả đo thật; báo rõ giới hạn split nếu thiếu metadata nguồn.
6. Smoke tests tối thiểu: mapping/split, preprocessing/inference, API ảnh hợp lệ/ảnh lỗi, CV không trực tiếp điều khiển bơm. Không giả kết quả camera hoặc Pi 4. CV stressed không đồng nghĩa thiếu nước.
7. Cập nhật README theo lệnh đã chạy. Commit nhỏ theo phase, báo cáo ngắn lệnh chạy, deliverables, metrics, lỗi/blocker; không tự push/merge nếu chưa được yêu cầu.
