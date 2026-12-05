# CV Pipeline — Plant Leaf Disease Detection

Version 0.1 | Scope: P1/P2 | Owner: CV module

## 1. Problem formulation

Input: RGB/JPEG từ camera cố định hướng vào cây cà chua. Output: tập bbox lá nhìn thấy + nhãn dấu hiệu bệnh + confidence. Không dùng bbox để suy ra tỷ lệ pixel tổn thương, không coi kết quả rỗng là khỏe mạnh; bệnh ngoài taxonomy là ngoài phạm vi model.

Baseline YOLO11n detection, pretrained COCO (`yolo11n.pt`), 640 px, laptop RTX 4050 nếu môi trường hỗ trợ. So sánh YOLO11s sau baseline. Model classification MobileNetV3 + PlantVillage chỉ là thí nghiệm riêng trên crop lá, không thay trực tiếp detector.

## 2. Sources & class taxonomy

- Primary: https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset ; paper https://arxiv.org/abs/1911.10317 . Repo có CSV train/test; kiểm tra cấu trúc thư mục ảnh và header thực tế, không hard-code giả định về nested path.
- Secondary: https://github.com/spMohanty/PlantVillage-Dataset (classification, không có bbox chuẩn detection). Không biến nhãn toàn ảnh thành bbox lá giả.
- Target-domain: ảnh ESP32-CAM tự thu thập; annotate bằng CVAT https://docs.cvat.ai/ . Có plant_id, camera_id, capture_session, timestamp, label reviewer và điều kiện ánh sáng.
- Lưu URL, git revision, license và checksum; đọc điều kiện giấy phép dữ liệu và model trước redistribution. Không đưa raw data vào Git repo.

Class candidates (chưa freeze): healthy, early_blight, late_blight, bacterial_spot, yellow_leaf_curl_virus. Audit tìm chính xác nhãn gốc; có thể chọn septoria hoặc bỏ lớp thiếu support. Healthy nghĩa không có triệu chứng nhìn thấy trong vùng quan sát, không chứng minh cây không bệnh. Chốt ID liên tục 0..N-1 sau C1; không thay map trong cùng dataset/model version.

## 3. P1 implementation contract

```text
cv/scripts/check_env.py
cv/scripts/make_raw_manifest.py   # P1.2 provenance: build/verify raw snapshot checksums
cv/scripts/audit_dataset.py
cv/scripts/plantdoc_annotations.py # P1.3/P1.5 shared: CSV/VOC parsing, reconciliation, box checks
cv/scripts/image_checks.py         # P1.3 shared: decode, EXIF, sha256, perceptual hashes
cv/scripts/prepare_dataset.py
cv/scripts/validate_dataset.py
cv/scripts/train.py          # P2
cv/scripts/evaluate.py       # P2
cv/scripts/predict.py        # P2
cv/configs/class-map.yaml
cv/configs/train.yaml
cv/requirements-torch.txt, cv/requirements.txt, cv/requirements-lock.txt
cv/tests/
datasets/manifests/plantdoc.raw-manifest.json, plantdoc.raw-files.csv
experiments/env/environment-report.{json,md}
experiments/data-audit/report.md
experiments/data-audit/stats.json
experiments/data-audit/{issues,images,near-duplicates}.csv, visual-review.md
experiments/data-audit/previews/   # generated, git-ignored (derived dataset images)
```

### 3.1 Environment and raw input

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Cài torch theo hướng dẫn chính thức tương ứng OS/driver/CUDA.
python -m pip install ultralytics pandas pillow opencv-python pyyaml pytest
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
mkdir -p datasets/raw
git clone https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git datasets/raw/plantdoc
git -C datasets/raw/plantdoc rev-parse HEAD
```

Nguồn PyTorch: https://pytorch.org/get-started/locally/ . Không giả định torch CUDA đã hoạt động; lưu pip freeze sau khi smoke test thành công. Không fallback CPU âm thầm cho training GPU.

### 3.2 Audit

Đọc CSV, xác minh schema thực tế (thường filename,width,height,class,xmin,ymin,xmax,ymax). Resolve đường dẫn ảnh độc nhất; nếu filename trùng ở nhiều thư mục thì báo lỗi hoặc phân giải có căn cứ. Decode ảnh và kiểm tra dimensions thật so với CSV. Audit box finite, class hợp lệ, x_min < x_max, y_min < y_max, nằm trong ảnh. Kiểm tra EXIF orientation và quy ước tọa độ trước convert. Box sai bị quarantine có reason; chỉ clip sai lệch nhỏ nếu chính sách được duyệt và có thống kê, không tự sửa hàng loạt.

Report theo TRAIN/TEST, class, số ảnh độc nhất và bbox, missing/corrupt images, invalid/duplicate boxes, mixed-class images, box size distribution, exact duplicate (hash), near duplicate (perceptual hash + review), sample visualizations. Tối thiểu 50 ảnh ngẫu nhiên phân tầng nếu đủ dữ liệu, thêm ảnh lỗi/nhỏ. Lưu seed. Không ghi số lượng khi chưa chạy.

### 3.3 Filter & split

Giữ các class cà chua đã duyệt. Nếu ảnh chứa lá cà chua ngoài taxonomy, không âm thầm bỏ bbox rồi coi lá đó là background; loại ảnh mixed-class chưa thể relabel đầy đủ hoặc review và gán nhãn theo chính sách được duyệt. Chỉ giữ negative image có chủ đích và đã review không chứa object mục tiêu.

Giữ TEST chính thức độc lập, không tune threshold/hyperparameter trên TEST. Tách validation từ TRAIN khoảng 15–20% theo group ảnh trùng/gần trùng và cân bằng class. Nếu duplicate cross-split, giữ TEST và loại bản TRAIN tương ứng, ghi rõ thay đổi. Self-collected split theo plant/session/camera setup, giữ holdout thực tế chưa dùng train. Nếu lớp thiếu support (gợi ý <20 ảnh độc lập ở val hoặc test), báo hạn chế; không coi ngưỡng này là đảm bảo thống kê. Freeze manifest trước training, seed mặc định 42.

### 3.4 Convert

Với ảnh W×H và bbox pixel xyxy (x_max,y_max theo convention đã xác minh):

```
x_center = (xmin + xmax) / (2*W)
y_center = (ymin + ymax) / (2*H)
w = (xmax - xmin) / W
h = (ymax - ymin) / H
```

Output YOLO mỗi dòng `class_id x_center y_center width height`, normalized. Validate round-trip, class IDs, positive area, normalized box in image, one image–one label file, no orphan. File label rỗng chỉ dành cho negative đã review. Dùng tên ảnh unique ổn định, manifest truy vết nguồn. Không resize ảnh trước convert nếu không cập nhật annotation.

```text
datasets/processed/plantdoc_tomato/
  images/{train,val,test}/
  labels/{train,val,test}/
  data.yaml
  manifest.csv
  dataset-version.json
```

`data.yaml` sinh từ mapping đã freeze; `path` trỏ absolute dataset root khi chạy (hoặc đường dẫn được resolve/test); `train: images/train`, `val: images/val`, `test: images/test`, `names` map ID → class. Không tạo data.yaml với 5 class giả định trước audit.

## 4. Training & experiment design (P2)

Smoke test sau C1:

```bash
yolo detect train model=yolo11n.pt data=datasets/processed/plantdoc_tomato/data.yaml epochs=3 imgsz=640 batch=8 device=0 seed=42 project=experiments name=smoke
```

Baseline E01:

```bash
yolo detect train model=yolo11n.pt data=datasets/processed/plantdoc_tomato/data.yaml epochs=100 imgsz=640 batch=8 device=0 seed=42 patience=20 optimizer=AdamW lr0=0.001 project=experiments name=E01_yolo11n_plantdoc
```

Giá trị khởi đầu, giảm batch khi OOM; ghi config thực tế và khác biệt. Augmentation phù hợp: flip, scale, crop giữ box hợp lệ, thay đổi sáng nhẹ; tránh hue mạnh làm sai triệu chứng. Ghi seed, model weight hash, library versions, git revision, split hash, elapsed time và GPU. Dùng best validation checkpoint. Chạy đánh giá test khi config/threshold đã freeze.

| ID | Model | Data | Evaluation |
|---|---|---|---|
| E01 | YOLO11n | PlantDoc | Public test + camera holdout nếu có |
| E02 | YOLO11s | Cùng PlantDoc | Cùng test |
| E03 | YOLO11n | PlantDoc + camera train | Cùng camera holdout |
| E04 | YOLO11s | PlantDoc + camera train | Cùng camera holdout |

Metrics: mAP50, mAP50–95, per-class AP, precision, recall, disease-class pooled recall (matching IoU ≥0.5, class đúng), confusion matrix, số ảnh/box per class, false-negative review; latency p50/p95 sau warm-up, model size, hardware. Threshold chọn trên val; threshold 0.25 chỉ là default thử nghiệm, không phải calibrated probability. Test không được dùng chọn threshold. Report public và target riêng. Nếu thiếu camera holdout, ghi BLOCKED_TARGET_VALIDATION.

## 5. Inference & result semantics

Pipeline: JPEG decode → kiểm tra kích thước/chất lượng → letterbox resize → YOLO inference → NMS → map bbox về pixel ảnh gốc → lưu predictions + metadata. Chất lượng ảnh kiểm tra blur/exposure theo ngưỡng thử nghiệm; ảnh không đạt → `unusable`, không báo healthy. `no_detections` nghĩa không phát hiện đối tượng đủ threshold. `ok` có detections; `failed` là lỗi kỹ thuật. Bbox `[xmin,ymin,xmax,ymax]` pixel ảnh gốc, max là biên loại trừ; score [0,1]. Class ID/name từ model version. Chỉ lưu một primary result cho mỗi (image_id, model_version, inference_config_version).

Server ban đầu PyTorch; ONNX Runtime sau khi so sánh prediction/metrics/latency với PyTorch cùng input. Không chạy YOLO11n mặc định trực tiếp trên ESP32-CAM.

## 6. Camera domain validation

Mục tiêu thu 500–1.000 ảnh đa dạng (không phải số liệu đã có), tránh hàng loạt frame gần giống. Bao phủ lá khỏe/triệu chứng, điểm mù, góc, thời điểm, blur, ánh sáng. Bệnh cần được xác minh với người có chuyên môn; không cố gây bệnh nguy hiểm cho cây. Đặt camera gần đủ để thấy đốm nhỏ, thử nhiều vị trí; ghi pixel size distribution. Negative cases gồm đất, tay, nền, lá che khuất. Nếu annotation không chắc, gắn review/quarantine. Không đo severity bằng diện tích bbox.

## 7. References

- YOLO11: https://docs.ultralytics.com/models/yolo11/
- Detection dataset format: https://docs.ultralytics.com/datasets/detect/
- Training: https://docs.ultralytics.com/modes/train/
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
- PlantDoc paper: https://arxiv.org/abs/1911.10317
- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
