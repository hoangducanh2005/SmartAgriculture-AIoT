# PRD — SmartAgriculture-AIoT

**Version:** 0.1 | **Status:** Draft | **Date:** 2026-12-05

## 1. Problem alignment

Người trồng cây nhỏ lẻ cần theo dõi môi trường và phát hiện sớm dấu hiệu bất thường mà không phải quan sát cây liên tục. Hệ thống cảm biến chỉ đo điều kiện môi trường; hình ảnh bổ sung thông tin trực quan về lá. Hệ thống hỗ trợ quyết định chăm sóc, không thay thế chẩn đoán chuyên gia.

## 2. Người dùng và mục tiêu

- Người chăm sóc cây: xem trạng thái môi trường, hình ảnh, cảnh báo; tưới thủ công hoặc bật tự động.
- Người vận hành/nhóm nghiên cứu: cấu hình ngưỡng theo chậu, theo dõi thiết bị, đánh giá model và truy vết lịch sử.
- Phạm vi MVP: một địa điểm trong nhà/nhà kính nhỏ, 1–3 chậu cà chua; một camera có vùng quan sát xác định, một bộ cảm biến và đường tưới cho mỗi zone được điều khiển. Một zone có thể tương ứng một chậu trong prototype.

## 3. High-level approach

ESP32 thu thập độ ẩm đất, nhiệt độ, độ ẩm không khí; tự điều khiển bơm theo ngưỡng đã hiệu chuẩn. ESP32-CAM chụp định kỳ. AI phát hiện các lá có dấu hiệu bất thường. Backend kết hợp kết quả với telemetry theo thời gian và quy tắc minh bạch. Website hiển thị hình ảnh có bounding box, trạng thái và lệnh tưới.

## 4. User journeys

| Tình huống | Hành vi mong muốn |
|---|---|
| Người dùng mở dashboard | Thấy số đo, thời gian cập nhật, trạng thái thiết bị, ảnh và kết quả CV gần nhất. |
| Đất khô kéo dài | Nếu chế độ AUTO và đủ điều kiện an toàn, bơm chạy một xung giới hạn; hệ thống ghi nhận và chờ đất thấm nước. |
| Người dùng yêu cầu tưới | Hệ thống kiểm tra quyền và interlock, trả trạng thái lệnh; giao diện chỉ xác nhận thành công sau ACK/kết quả thiết bị. |
| Lá có dấu hiệu bệnh | Hiển thị vùng lá, nhãn nghi ngờ và confidence; gợi ý kiểm tra trực tiếp, không tự phun thuốc hoặc tưới chỉ vì AI dự đoán bệnh. |
| Camera không thấy lá/ảnh mờ | Hiển thị chưa đủ thông tin, không suy luận cây khỏe. |
| Mạng hoặc sensor lỗi | Hiển thị offline/stale; điều khiển cục bộ chỉ tiếp tục nếu dữ liệu và cấu hình an toàn còn hợp lệ; mặc định bơm tắt khi lỗi. |

## 5. Functional requirements

| ID | Requirement | Priority | Acceptance |
|---|---|---|---|
| FR-01 | Thu thập telemetry | Must | Lưu số đo hợp lệ theo zone, thời gian; lỗi sensor không bị biểu diễn thành 0. |
| FR-02 | Tưới tự động | Must | Ngưỡng thấp/cao có hysteresis, cooldown, giới hạn thời gian và lượng tưới theo cấu hình. |
| FR-03 | Điều khiển thủ công | Must | Có lệnh START có giới hạn và STOP; xác nhận kết quả, không chạy lặp do retry. |
| FR-04 | Chụp ảnh định kỳ | Must | Ảnh có ID, zone, camera, timestamp và metadata; không mất trạng thái khi inference lỗi. |
| FR-05 | Nhận diện lá | Must | Model trả bounding box, class, confidence, model version; hỗ trợ kết quả rỗng/không đủ dữ liệu. |
| FR-06 | Khuyến nghị | Must | Rule engine dùng kết quả hợp lệ, ghi rule/version và dữ liệu nguồn; không chẩn đoán tuyệt đối. |
| FR-07 | Dashboard & lịch sử | Must | Biểu đồ sensor, ảnh có box, danh sách cảnh báo, nhật ký tưới, thời điểm cập nhật. |
| FR-08 | Cấu hình zone | Must | Ngưỡng, mode, khoảng chụp, giới hạn tưới, phiên bản cấu hình; kiểm tra giá trị hợp lệ. |
| FR-09 | Đăng nhập/quyền | Must trước điều khiển qua mạng | Viewer chỉ xem; operator có quyền gửi lệnh cho zone được cấp. |
| FR-10 | Phân vùng tổn thương và dự báo | Later | Không nằm trong MVP; cần dữ liệu và đánh giá riêng. |

## 6. Yêu cầu phi chức năng và chỉ tiêu đề xuất

- Telemetry mặc định thử nghiệm mỗi 30 giây, ảnh mỗi 15 phút; điều chỉnh sau khi đo môi trường. Dashboard đánh dấu telemetry stale sau 90 giây và ảnh stale sau 45 phút (cấu hình theo cadence).
- Mục tiêu thử nghiệm inference server: p95 ≤ 2 giây/ảnh (không gồm upload); báo cáo thiết bị, resolution và warm-up. Mục tiêu dashboard cập nhật ≤ 5 giây sau khi backend lưu kết quả trong LAN.
- Chỉ tiêu CV sơ bộ: mAP50 ≥ 0.60 và recall lớp bệnh gộp ≥ 0.70 ở ngưỡng chọn trên validation; không coi đây là số đo hiện có. Chốt lại với chủ dự án sau audit, công bố per-class và tập test camera thực tế độc lập; nếu không đủ support, ghi không đủ bằng chứng.
- Pilot 24 giờ có kiểm soát: lưu ≥ 95% số telemetry dự kiến trong điều kiện mạng ổn định; thử offline, khởi động lại, lệnh trùng, sensor lỗi và STOP. Không có lần bơm vượt thời gian giới hạn trong test.
- Không dùng điện lưới trực tiếp cho prototype; chọn driver, nguồn DC, bảo vệ tải cảm ứng và cách ly nước phù hợp. Không cấp bơm từ GPIO. Thiết bị mặc định OFF khi boot/reset.
- Không public MQTT/API điều khiển bơm nếu chưa có authentication, authorization, TLS hoặc mạng riêng được kiểm soát.

## 7. Out of scope

Chẩn đoán mọi bệnh, đo NPK bằng hình ảnh, tự động phun hóa chất, dự báo năng suất, điều khiển nhà kính quy mô thương mại, VLM, mobile app, tự động tưới dựa riêng trên CV, segmentation và learned multimodal fusion.

## 8. Rủi ro / giả định

Dataset public không đại diện đầy đủ cho camera; bệnh có thể giống thiếu dinh dưỡng; camera cố định có điểm mù; sensor độ ẩm phải hiệu chuẩn theo đất; bơm không có flow meter nên trạng thái ON không chứng minh nước đã chảy. Chưa xác nhận class, hardware cụ thể, điều kiện trồng và dữ liệu bệnh thật. Mọi ngưỡng định lượng trong tài liệu là mục tiêu/giá trị thử nghiệm, không phải kết quả đã đo hay khuyến cáo nông học.
