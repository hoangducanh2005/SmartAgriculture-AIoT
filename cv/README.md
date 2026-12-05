# CV module

Phase hiện tại: **P1 — Dataset & Data Engineering**. Chưa train model (chờ checkpoint C1).

## Môi trường (P1.1)

Dev env đã kiểm tra (xem `experiments/env/environment-report.md`): Ubuntu 24.04, Python 3.11.17 (uv-managed), torch 2.14.1+cu130, RTX 4050 Laptop 6 GB, NVIDIA driver 580.178.04 (CUDA 13.0).

```bash
# từ thư mục gốc repo
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip install -r cv/requirements-torch.txt   # torch từ index PyTorch cu130
VIRTUAL_ENV=.venv uv pip install -r cv/requirements.txt         # ultralytics, pandas, ...
# hoặc cài đúng phiên bản đã pin:
# VIRTUAL_ENV=.venv uv pip install -r cv/requirements-lock.txt \
#     --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match

.venv/bin/python -I cv/scripts/check_env.py --require-cuda --out-dir experiments/env
```

- `requirements-torch.txt`: torch/torchvision + index URL. Driver khác → đổi `cu130` theo https://pytorch.org/get-started/locally/.
- `requirements.txt`: dependency trực tiếp. `requirements-lock.txt`: `uv pip freeze` sau khi `check_env.py` PASS.
- `check_env.py --require-cuda` trả exit code 1 nếu không có CUDA (không fallback CPU âm thầm).
- Import `ultralytics` lần đầu tạo file `~/.config/Ultralytics/settings.json` với `sync: True` (analytics ẩn danh của Ultralytics khi train/val/predict). Cần quyết định tắt (`yolo settings sync=False`) trước P2.

## Raw dataset (P1.2)

Xem `datasets/README.md`. Script: `cv/scripts/make_raw_manifest.py build|verify`.

## Tests

```bash
.venv/bin/python -m pytest cv/tests -v
```

Test chỉ dùng fixture synthetic sinh trong thư mục tạm; không cần GPU hay dataset thật.

## Quy ước an toàn khi đọc dữ liệu tải về

Dữ liệu trong `datasets/raw/` là dữ liệu bên thứ ba chưa tin cậy: không chạy code trong đó, không `cd` vào đó để chạy Python, chạy script đọc dữ liệu bằng `python -I`.
