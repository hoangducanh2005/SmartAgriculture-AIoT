# Development Plan

Version 0.1 — Draft. CV-first; chỉ triển khai phase được giao. Các gate không được tự đánh dấu PASS khi thiếu bằng chứng.

## P1 — Project setup, Data Audit & Preparation

| ID | Công việc | Artifact | Acceptance |
|---|---|---|---|
| P1.1 | Tạo repo, môi trường, gitignore | README, dependency lock, environment report | Python, torch, CUDA, ultralytics import được; GPU status được ghi; version thực tế được pin. |
| P1.2 | Tải PlantDoc Detection | Raw snapshot + manifest | URL, commit hash, license, checksum, file counts; dữ liệu raw không sửa. |
| P1.3 | Audit | experiments/data-audit/{report.md,stats.json,previews/} | Thống kê class và số ảnh/box, lỗi, duplicate, kiểm tra ≥ 50 ảnh hoặc tất cả nếu ít hơn. |
| P1.4 | Class proposal | cv/configs/class-map.yaml + report | Mapping nhãn gốc, class ID, support mỗi split, chính sách loại ảnh; được chủ dự án duyệt trước khi freeze. |
| P1.5 | Convert & split | datasets/processed/plantdoc_tomato/ | Tách validation từ TRAIN; TEST giữ nguyên nguồn; group duplicate; no leakage; labels hợp lệ. |
| P1.6 | Unit test + smoke data load | cv/tests/ + logs | Conversion test, invalid bbox, duplicate split, image/label consistency; data loader đọc được. |

**C1 (DATA_READY):** hoàn thành P1.1–P1.6, không còn lỗi blocker, class map được duyệt, validation/test đủ support hoặc có ghi rõ hạn chế và kế hoạch bổ sung. Không train chính thức trước C1.

## P2 — CV baseline

| ID | Công việc | Acceptance |
|---|---|---|
| P2.1 | 3 epoch smoke train | Có log và checkpoint; không lỗi NaN, OOM hoặc data loader. |
| P2.2 | E01 YOLO11n | Train theo config đã pin; lưu best.pt, curves, args, dataset version. |
| P2.3 | Validation | Per-class metrics, PR curves, confusion matrix, false positives/negatives; chọn threshold trên val. |
| P2.4 | Test & inference | Đánh giá test đóng băng; báo cáo latency p50/p95; inference JSON và ảnh overlay. |
| P2.5 | Camera pilot | Thu ảnh camera thật; tách holdout theo plant/session, annotation được review. |

**C2 (BASELINE_VALIDATED):** pipeline reproducible, metrics test có thật, ảnh minh họa, giới hạn domain shift rõ ràng. Nếu chưa đạt mục tiêu PRD, đánh dấu BASELINE_ONLY và lập kế hoạch cải thiện; có thể tích hợp prototype nhưng không tuyên bố đủ độ tin cậy triển khai.

## P3 — IoT foundation

- P3.1 Inventory linh kiện: xác nhận board, sensor, nguồn, bơm, driver; lập sơ đồ theo datasheet đúng linh kiện.
- P3.2 Đọc sensor, hiệu chuẩn độ ẩm, đánh dấu invalid; test sensor rời và mất kết nối.
- P3.3 Firmware state machine: OFF/AUTO/MANUAL, watchdog, timeout, cooldown, giới hạn ngân sách tưới, boot OFF; test tải giả trước bơm.
- P3.4 MQTT telemetry, state, command ACK/result; chống lặp command, config version.
- P3.5 ESP32-CAM capture JPEG, HTTP upload, retry hữu hạn; kiểm tra ảnh và PSRAM.

**C3:** telemetry ổn định, camera upload thành công, thử mất mạng/reset/sensor lỗi/command duplicate/STOP; bơm không vượt limit.

## P4 — Backend & integration

- P4.1 PostgreSQL migrations, device registry, API auth, lưu ảnh ngoài DB.
- P4.2 MQTT ingest, idempotency, lưu telemetry/state, command lifecycle.
- P4.3 CV worker dùng best.pt, hàng đợi/job status, ảnh và predictions có model version.
- P4.4 Rule engine: kết hợp sensor gần thời điểm ảnh, stale gating, alert dedup.
- P4.5 Integration tests: mock device trước hardware; upload→inference→alert; command→ACK→result; timeout/retry.

**C4:** API/MQTT phù hợp hợp đồng; test end-to-end qua mock và một thiết bị thật; auth, offline, stale, lỗi inference được kiểm tra.

## P5 — Web dashboard & MVP pilot

- P5.1 Dashboard, charts, ảnh overlay, status/staleness.
- P5.2 Điều khiển tưới theo quyền; phân biệt accepted/running/succeeded/failed/expired/unknown.
- P5.3 Lịch sử cảnh báo, tưới, cấu hình zone; kiểm thử UI.
- P5.4 Pilot 24 giờ, checklist FR-01–FR-09, demo script, known issues.

**C5:** end-to-end demo, có log/test evidence; pilot đạt mục tiêu an toàn. CV chưa đạt chỉ tiêu thì ghi rõ prototype có giới hạn.

## P6 — R&D (optional)

E02 YOLO11s cùng dataset; E03/E04 fine-tune bằng dữ liệu camera; đánh giá trên cùng holdout. Segmentation cần mask lá và lesion; fusion học máy cần dữ liệu ảnh + sensor đồng thời + nhãn đáng tin cậy. Không trộn metrics classification và detection.

## Thứ tự làm việc ban đầu (ước lượng prototype, không phải deadline)

Ngày 1–4 P1; ngày 5–8 P2; ngày 8–10 P3 nếu linh kiện có sẵn; ngày 10–12 P4; ngày 12–14 P5. Dữ liệu bệnh camera, kiểm tra nông học và pilot có thể kéo dài hơn. P3 có thể chuẩn bị linh kiện song song nhưng không mở rộng code khi chưa chốt scope.

## Definition of Done

Mỗi task có artifact, test/log, version, cách tái lập, known limitations và cập nhật changelog. Không dùng số liệu giả; fixture phải gắn nhãn synthetic. Báo cáo PASS/FAIL/BLOCKED rõ ràng.
