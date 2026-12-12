# PRD - Visual Plant Stress Classification

## 1. Mục tiêu và phạm vi
Xây dựng CV module phân loại biểu hiện stress nhìn thấy trên vùng tán lá từ camera ESP32-CAM top-down. Hỗ trợ cảnh báo chăm sóc cây kết hợp dữ liệu IoT; không xác định cây thiếu nước chỉ từ ảnh.

| ID | Class | Ý nghĩa |
|---|---|---|
| 0 | healthy | Không thấy biểu hiện stress rõ theo phạm vi nhãn AGM-HS |
| 1 | stressed | Có biểu hiện stress trực quan theo nhãn AGM-HS |

`unknown` là trạng thái từ chối dự đoán, không phải class train. Không detection, segmentation, phân loại từng triệu chứng, tên bệnh hay ước lượng mức độ stress. MVP chạy laptop; Pi 4 optional.

## 2. Dataset và chuẩn bị
- Nguồn: [AGM-HS](https://huggingface.co/datasets/deep-plants/AGM_HS); [Sama et al., ICCV Workshops 2023](https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/html/Sama_A_new_Large_Dataset_and_a_Transfer_Learning_Methodology_for_ICCVW_2023_paper.html). Dataset card ghi license `cc`; lưu thông tin license/revision thực tế, xác minh điều khoản trước khi phân phối lại.
- Kỳ vọng 6.127 ảnh RGB 120 x 120, `healthy`: 3.798, `stressed`: 2.329; 14 nhóm crop_type (không nhất thiết 14 loài sinh học), dung lượng tải khoảng 22 MB. Ảnh là patch chọn từ ảnh khay rau chụp top-down, chủ yếu có dấu hiệu khỏe/stress rõ; không phải ảnh toàn bộ chậu cây và không có nhãn nguyên nhân thiếu nước.
- Download bằng `datasets.load_dataset("deep-plants/AGM_HS", split="train")`; pin revision khi chạy chính thức. Dùng `image`, `label`, `crop_type`; bỏ qua `mask`. Kiểm tra schema thực tế trước khi convert (dataset viewer dùng `label`, mô tả card có `labels`). Không suy diễn nhãn từ mask hoặc crop_type.
- Audit ảnh hỏng, nhãn, class/crop distribution, trùng lặp và ảnh gần trùng. Tạo manifest: `image_id,path,crop_type,label,class_id,group_id,split`. Dataset công bố một split train; tạo train/val/test 70/15/15, seed 42, stratify class và giữ nhóm crop nếu khả thi (cân bằng crop_type giữa các split, không dùng nó làm ID của cây). Nếu có ID khay/cây/phiên, group theo nguồn; nếu không có, group các ảnh trùng/gần trùng nhận diện được và báo nguy cơ leakage còn lại. Không tune bằng test. Lưu manifest cố định, báo số mẫu thật và lý do loại mẫu.
- RGB, resize 224 x 224 giữ tỷ lệ + padding nếu cần, ImageNet normalization. Train-only augmentation: lật/xoay nhẹ và sáng nhẹ; không biến đổi màu mạnh vì màu lá là tín hiệu. Val/test không augmentation. Weighted cross-entropy từ phân bố train.

## 3. Model và inference camera
- MobileNetV3-Small pretrained ImageNet (torchvision), head 2 logits, softmax. AdamW lr 3e-4, batch 32, tối đa 15 epochs, early stopping patience 4; chọn best checkpoint theo val macro F1. Đây là default tối giản, giảm batch nếu OOM, không sweep.
- Camera top-down nhìn rõ vùng lá, hạn chế đất/chậu và nền. MVP dùng một ROI cố định cho mỗi chậu (tọa độ chuẩn hóa trong config), hoặc toàn ảnh nếu framing đã tương đương patch tán lá. Không giả định một lá đơn hay đánh giá từng lá riêng. Nếu cần chỉnh framing thì điều chỉnh camera/ROI, không thêm detector.
- Dùng cùng preprocessing cho train và inference. Từ chối ảnh lỗi, ROI rỗng hoặc không đủ chất lượng rõ ràng. Ngưỡng confidence mặc định 0.6, xem xét trên val rồi cố định; dưới ngưỡng trả `unknown`. Không coi softmax là xác suất chẩn đoán đã hiệu chuẩn hoặc cơ chế OOD đáng tin tuyệt đối.
- AGM-HS có domain shift với ESP32-CAM: khác giống cây, ánh sáng, kích thước patch và môi trường. Không khẳng định model hỗ trợ mọi loài hoặc toàn bộ tán cây; test ảnh camera thật.

## 4. API và tích hợp IoT
Tái sử dụng backend; nếu chưa có API CV, dùng FastAPI. `POST /api/cv/predict` nhận multipart `image` JPEG/PNG, `plant_id` tùy chọn. Validate file và giới hạn kích thước; load model một lần. ROI theo config. Ví dụ response (số liệu minh họa):
```json
{
  "status": "ok",
  "class": "stressed",
  "confidence": 0.89,
  "probabilities": {"healthy": 0.11, "stressed": 0.89},
  "latency_ms": 35.0,
  "model_version": "agm-hs-mobilenetv3-small-v1"
}
```
Confidence thấp: `status=uncertain`, `class=unknown`, vẫn trả probabilities. Ảnh lỗi: HTTP 400/413/415 thích hợp, không trả dự đoán chắc chắn. Dashboard hiển thị ảnh, class, confidence, thời điểm; lưu lịch sử nếu hạ tầng hiện có hỗ trợ. CV cập nhật cảnh báo, không gọi lệnh bơm.

| CV | Độ ẩm đất | Hành động |
|---|---|---|
| healthy | Thấp | Yêu cầu tưới theo ngưỡng và interlock |
| stressed | Thấp | Cảnh báo stress + đất khô; tưới theo quy tắc cảm biến |
| stressed | Bình thường/cao | Cảnh báo kiểm tra nguyên nhân; không tưới thêm do AI |
| healthy | Bình thường/cao | Tiếp tục theo dõi |
| unknown/ảnh lỗi | Bất kỳ | Không kết luận CV; tưới vẫn theo cảm biến |

Ngưỡng độ ẩm phải hiệu chuẩn cho cảm biến và đất; giữ cooldown, giới hạn thời gian bơm và fail-safe hiện có. Sensor lỗi/stale: không tự tưới dựa vào CV.

## 5. Nghiệm thu MVP
- Manifest, audit, split, config, class mapping và best checkpoint có thể tái lập.
- Báo cáo test AGM-HS: accuracy, macro F1, precision/recall/F1/support từng class, confusion matrix; latency median/p95 batch 1 trên thiết bị xác định (gồm preprocessing + model). Không đặt hay bịa kết quả trước khi train.
- Kiểm tra tối thiểu 20 ảnh camera thực tế độc lập nếu có phần cứng; có nhiều điều kiện ánh sáng, trạng thái và ít nhất 2 nhóm cây nếu khả thi. Ground truth phải được review; nếu không có chỉ báo cáo demo định tính, không công bố accuracy. Thiếu camera ghi blocker.
- Demo ảnh camera/file -> API -> dashboard/cảnh báo, kiểm tra CV không trực tiếp kích hoạt bơm. README có lệnh thực chạy.
- Pi 4 optional: export model sang TFLite hoặc ONNX Runtime (chọn một runtime tương thích), kiểm tra parity/latency, không chặn MVP.

## 6. Future Work (deferred)
Tatsoi Image-Environment: mở rộng sang phân loại nhiều triệu chứng (vàng lá, héo lá, xoăn lá) và nghiên cứu kết hợp sensor. Chỉ ghi nhận định hướng; chưa tải, audit, train, viết pipeline hay cam kết taxonomy/model cụ thể.
