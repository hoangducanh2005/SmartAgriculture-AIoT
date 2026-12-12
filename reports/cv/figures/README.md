# Biểu đồ kết quả train / test

_Sinh bởi `python -m src.cv.figures` từ `reports/cv/training/` và `reports/cv/evaluation/metrics.json`; không sửa tay._

Model `agm-hs-mobilenetv3-small-v1`, checkpoint epoch 4 (sha256 `ee7e2d8ce6ef…`), manifest sha256 `1eaca05018ce…`, dataset revision `94e3b17fbb`.
Màu cố định theo tập dữ liệu: **test** xanh dương, **val** cam, **train** xanh ngọc.

## 1. Quá trình train — `01_training_curves.png`

![](01_training_curves.png)

| epoch | train loss | val loss | train macro F1 | val macro F1 | val acc | best |
|---|---|---|---|---|---|---|
| 1 | 0.41288 | 0.5617 | 0.79851 | 0.69592 | 0.70866 | ✓ |
| 2 | 0.26653 | 0.5588 | 0.88511 | 0.73506 | 0.74691 | ✓ |
| 3 | 0.22305 | 0.32945 | 0.90154 | 0.8434 | 0.85264 | ✓ |
| 4 | 0.1781 | 0.33354 | 0.92527 | 0.88102 | 0.88976 | ✓ |
| 5 | 0.15771 | 0.34786 | 0.93366 | 0.86523 | 0.87402 |  |
| 6 | 0.13468 | 0.31901 | 0.94517 | 0.87857 | 0.88864 |  |
| 7 | 0.11363 | 0.41723 | 0.95209 | 0.83057 | 0.83915 |  |
| 8 | 0.10827 | 0.35309 | 0.95647 | 0.8758 | 0.88751 |  |

Early stopping sau 8 epoch; chọn epoch 4 theo val macro F1. Train 68.0 s trên NVIDIA GeForce RTX 4050 Laptop GPU.

## 2. Confusion matrix — `02_confusion_matrix_test.png`, `03_confusion_matrix_val_test.png`

![](02_confusion_matrix_test.png)

![](03_confusion_matrix_val_test.png)

Hàng = nhãn thật, cột = dự đoán.

| tập | thật \ dự đoán | healthy | stressed |
|---|---|---|---|
| val | healthy | 516 | 61 |
| val | stressed | 37 | 275 |
| test | healthy | 493 | 81 |
| test | stressed | 42 | 262 |

## 3. Metrics val vs test — `04_metrics_val_vs_test.png`

![](04_metrics_val_vs_test.png)

| metric | val | test |
|---|---|---|
| Accuracy | 0.890 | 0.860 |
| Macro F1 | 0.881 | 0.849 |
| Macro precision | 0.876 | 0.843 |
| Macro recall | 0.888 | 0.860 |
| healthy precision | 0.933 | 0.921 |
| healthy recall | 0.894 | 0.859 |
| healthy f1 | 0.913 | 0.889 |
| stressed precision | 0.818 | 0.764 |
| stressed recall | 0.881 | 0.862 |
| stressed f1 | 0.849 | 0.810 |
| healthy support | 577 | 574 |
| stressed support | 312 | 304 |

Val đã được dùng để chọn checkpoint nên lạc quan; **test** là ước lượng không chệch trên AGM-HS.

## 4. Accuracy theo crop_type (test) — `05_test_accuracy_by_crop.png`

![](05_test_accuracy_by_crop.png)

| crop_type | n | lỗi | accuracy |
|---|---|---|---|
| m1b | 16 | 6 | 0.625 |
| zx1 | 131 | 39 | 0.702 |
| y1 | 23 | 4 | 0.826 |
| wh7 | 31 | 5 | 0.839 |
| bx | 58 | 7 | 0.879 |
| rx3 | 43 | 5 | 0.884 |
| tu1 | 26 | 3 | 0.885 |
| ida | 121 | 13 | 0.893 |
| by | 134 | 14 | 0.896 |
| idb | 88 | 9 | 0.898 |
| tu3 | 119 | 12 | 0.899 |
| m1a | 54 | 4 | 0.926 |
| y2 | 28 | 2 | 0.929 |
| tu2 | 6 | 0 | 1.000 |

## 5. Ngưỡng confidence (val) — `06_val_confidence_threshold.png`

![](06_val_confidence_threshold.png)

| ngưỡng | tỉ lệ được kết luận | số `unknown` | accuracy (được kết luận) | macro F1 (được kết luận) |
|---|---|---|---|---|
| 0.50 | 100.0% | 0 | 0.890 | 0.881 |
| 0.55 | 97.8% | 20 | 0.893 | 0.884 |
| 0.60 | 95.5% | 40 | 0.899 | 0.891 |
| 0.65 | 92.7% | 65 | 0.905 | 0.897 |
| 0.70 | 90.3% | 86 | 0.914 | 0.907 |
| 0.75 | 89.0% | 98 | 0.917 | 0.909 |
| 0.80 | 86.8% | 117 | 0.924 | 0.917 |
| 0.85 | 82.8% | 153 | 0.933 | 0.928 |
| 0.90 | 77.1% | 204 | 0.942 | 0.937 |
| 0.95 | 68.1% | 284 | 0.954 | 0.951 |

Test tại ngưỡng cố định 0.6: 95.2% ảnh được kết luận (42 `unknown`), accuracy trên phần đó 0.874. Softmax không phải xác suất đã hiệu chuẩn.

## 6. Latency batch 1 (decode JPEG + tiền xử lý + model + softmax)

| thiết bị | n | median ms | p95 ms | mean ms |
|---|---|---|---|---|
| NVIDIA GeForce RTX 4050 Laptop GPU (cuda, 10 threads) | 200 | 6.72 | 7.493 | 6.814 |
| 13th Gen Intel(R) Core(TM) i7-13620H (cpu, 10 threads) | 200 | 9.541 | 10.291 | 9.642 |

## Giới hạn

- Số liệu chỉ trên AGM-HS (một vertical farm, patch 120×120 cận cảnh). Chưa kiểm chứng trên ảnh ESP32-CAM thật.
- 123 ảnh test bị dự đoán sai; ảnh minh họa ở `reports/cv/previews/test_errors.jpg` (chỉ có trên máy, gitignored vì chứa pixel dataset).
