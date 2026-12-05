# Datasets — provenance

`datasets/raw/` và `datasets/processed/` **không commit** (xem `.gitignore`). Chỉ commit manifest/provenance trong `datasets/manifests/`. Raw data là bất biến: không sửa, đổi tên hay xóa file trong `datasets/raw/`.

## PlantDoc Object Detection (raw snapshot) — P1.2

| Trường | Giá trị (đã xác minh 2026-12-05) |
|---|---|
| Nguồn | https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git |
| Branch / commit | `master` @ `4730a233a555b30ee98e0879c63ad25d82407455` (commit date 2022-02-21T21:33:39+05:30, "Update README.md") |
| Cách lấy | `git clone` đầy đủ lịch sử (không shallow), không dùng Git LFS (0 file LFS pointer) |
| Vị trí local | `datasets/raw/plantdoc/` (worktree clean so với commit) |
| License | CC BY 4.0 — `LICENSE.txt` (sha256 `95df2e9564862e51d69683a899b6dcc8218d577057bdf67322880769ff85f29e`); GitHub API cũng báo `CC-BY-4.0` |
| Paper | https://arxiv.org/abs/1911.10317 ; https://doi.org/10.1145/3371158.3371196 (CoDS-COMAD 2020) |
| Manifest | `datasets/manifests/plantdoc.raw-manifest.json`, checksum từng file: `datasets/manifests/plantdoc.raw-files.csv` |
| Fingerprint | `tree_sha256 = 5f32e04d61193832283e9630ef5e701ba106a9998d0f267c86c788e796fbe3e0` (5.200 file, 1.009.813.410 bytes, không tính `.git/`) |

### Tái lập

```bash
git clone https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git datasets/raw/plantdoc
git -C datasets/raw/plantdoc checkout 4730a233a555b30ee98e0879c63ad25d82407455   # nếu upstream đã đổi
.venv/bin/python -I cv/scripts/make_raw_manifest.py verify \
    --raw-dir datasets/raw/plantdoc --name plantdoc --out-dir datasets/manifests   # phải in VERIFY: OK
```

Manifest được sinh bằng:

```bash
.venv/bin/python -I cv/scripts/make_raw_manifest.py build \
  --raw-dir datasets/raw/plantdoc --name plantdoc --out-dir datasets/manifests \
  --source-url https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git \
  --expected-commit 4730a233a555b30ee98e0879c63ad25d82407455 --license-spdx CC-BY-4.0 \
  --paper "https://arxiv.org/abs/1911.10317 ; https://doi.org/10.1145/3371158.3371196" \
  --raw-dir-label datasets/raw/plantdoc
```

### Số file thô theo thư mục (chỉ đếm file trên đĩa, chưa phải số liệu annotation)

| Thư mục | Ảnh (theo phần mở rộng) | `.xml` | Khác |
|---|---|---|---|
| `TRAIN/` | 2.364 = 2.355 `.jpg` + 1 `.jpeg` + 1 `.png` + 7 tên có query-string URL (vd. `.jpg?w=300&h=200`) | 2.356 | — |
| `TEST/` | 239 `.jpg` | 237 | — |
| gốc | — | — | `train_labels.csv`, `test_labels.csv`, `README.md`, `LICENSE.txt` |

### Quan sát ban đầu từ P1.2 (đã được audit P1.3 giải thích — xem `experiments/data-audit/report.md`)

- Số file ảnh ≠ số file `.xml` ở cả TRAIN (2.364 vs 2.356) và TEST (239 vs 237); tổng file ảnh 2.603 trong khi README upstream nêu "2,598 data points". Audit phải đối chiếu ảnh ↔ XML ↔ CSV thay vì giả định.
- 7 file TRAIN có ký tự `?`, `=`, `&` trong tên; cần resolve đường dẫn cẩn thận và sinh tên ổn định khi convert (không đổi tên trong raw).
- Phần mở rộng không đồng nhất (`.jpg`, `.jpeg`, `.png`): kiểm tra định dạng thật bằng decode, không dựa vào đuôi file.

### License / attribution

CC BY 4.0 yêu cầu ghi công tác giả, link license và nêu rõ thay đổi khi chia sẻ dữ liệu đã chỉnh sửa (dataset processed là Adapted Material). README upstream ghi ảnh được **thu thập từ internet** ("internet scraped images"); bản quyền từng ảnh gốc chưa được xác minh độc lập. Trước khi phân phối lại dữ liệu raw/processed hoặc thương mại hóa, cần chủ dự án xem xét (AGENTS.md: hỏi trước khi redistribution). Trích dẫn:

> D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, N. Batra. *PlantDoc: A Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020, pp. 249–253. doi:10.1145/3371158.3371196
