"""Tests for P2: metrics, preprocessing, model/checkpoint and the training loop.

CPU only, SYNTHETIC images, random init (no pretrained-weight download).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")  # training-machine tests; skipped on the Raspberry Pi
import torch
import yaml
from PIL import Image

from src.cv import train
from src.cv.config import load_config
from src.cv.data import read_manifest
from src.cv.metrics import classification_metrics, confusion_matrix
from src.cv.model import build_model, load_checkpoint, save_checkpoint
from src.cv.preprocess import Preprocess, build_transform, letterbox, mean_fill

CLASSES = ["healthy", "stressed"]


# ----------------------------------------------------------------------------- metrics


def test_metrics_match_hand_computation() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    cm = confusion_matrix(y_true, y_pred, 2)
    assert cm == [[3, 1], [2, 4]]
    m = classification_metrics(cm, CLASSES)
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["per_class"]["healthy"]["precision"] == pytest.approx(3 / 5)
    assert m["per_class"]["healthy"]["recall"] == pytest.approx(3 / 4)
    assert m["per_class"]["stressed"]["precision"] == pytest.approx(4 / 5)
    assert m["per_class"]["stressed"]["recall"] == pytest.approx(4 / 6)
    f1_h, f1_s = 2 * .6 * .75 / 1.35, 2 * .8 * (4 / 6) / (.8 + 4 / 6)
    assert m["macro_f1"] == pytest.approx((f1_h + f1_s) / 2)
    assert m["per_class"]["stressed"]["support"] == 6


def test_metrics_zero_division_is_zero() -> None:
    m = classification_metrics(confusion_matrix([0, 0], [0, 0], 2), CLASSES)
    assert m["per_class"]["stressed"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert m["macro_f1"] == pytest.approx(0.5)


def test_class_weights_inverse_frequency() -> None:
    assert train.class_weights([30, 10]) == pytest.approx([40 / 60, 40 / 20])
    with pytest.raises(ValueError):
        train.class_weights([5, 0])


# ----------------------------------------------------------------------------- preprocessing


def test_letterbox_keeps_aspect_and_pads_with_mean() -> None:
    cfg = load_config()
    fill = mean_fill(cfg["preprocess"]["mean"])
    out = letterbox(Image.new("RGB", (200, 100), (255, 0, 0)), 224, fill)
    assert out.size == (224, 224)
    assert out.getpixel((0, 0)) == fill and out.getpixel((112, 112)) == (255, 0, 0)
    assert letterbox(Image.new("RGB", (120, 120)), 224, fill).size == (224, 224)


def test_preprocess_shape_normalisation_and_padding_near_zero() -> None:
    cfg = load_config()
    pre = Preprocess(cfg["preprocess"])
    x = pre(Image.new("L", (300, 100), 128))  # grayscale, non-square -> RGB + letterbox
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert x[:, 0, 0].abs().max() < 0.02  # padded pixel = mean colour -> ~0 after normalisation


def test_eval_transform_is_deterministic_and_train_transform_keeps_shape() -> None:
    cfg = load_config()
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 120, 3), dtype=np.uint8))
    ev = build_transform(cfg, train=False)
    assert torch.equal(ev(img), ev(img))
    assert build_transform(cfg, train=True)(img).shape == (3, 224, 224)


# ----------------------------------------------------------------------------- model / checkpoint


def test_model_output_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model(2, pretrained=None).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = model(x)
    assert ref.shape == (2, 2)
    meta = {"classes": CLASSES, "model_version": "test", "preprocess": load_config()["preprocess"]}
    save_checkpoint(tmp_path / "best.pt", model, meta)
    loaded, loaded_meta = load_checkpoint(tmp_path / "best.pt")
    assert loaded_meta == meta and not loaded.training
    with torch.no_grad():
        assert torch.allclose(loaded(x), ref)


# ----------------------------------------------------------------------------- training loop


def synthetic_setup(tmp: Path, epochs: int = 2) -> Path:
    """SYNTHETIC data: healthy = green-ish, stressed = yellow-ish noise images; a test row with a
    missing file proves the training loop never reads the test split."""
    rng = np.random.default_rng(0)
    img_dir = tmp / "images"
    img_dir.mkdir()
    rows = []
    for split, n in (("train", 8), ("val", 4)):
        for cid, base in enumerate(((40, 140, 40), (180, 170, 40))):
            for i in range(n):
                arr = np.clip(rng.normal(base, 25, (120, 120, 3)), 0, 255).astype(np.uint8)
                path = img_dir / f"{split}_{cid}_{i}.png"
                Image.fromarray(arr).save(path)
                rows.append({"image_id": path.stem, "path": str(path), "crop_type": "c", "label": CLASSES[cid],
                             "class_id": cid, "group_id": path.stem, "split": split, "source_index": 0, "sha256": ""})
    rows.append({"image_id": "t0", "path": str(img_dir / "missing.png"), "crop_type": "c", "label": "healthy",
                 "class_id": 0, "group_id": "t0", "split": "test", "source_index": 0, "sha256": ""})
    manifest = tmp / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = load_config()
    cfg["dataset"]["manifest"] = str(manifest)
    cfg["reports_dir"] = str(tmp / "reports")
    cfg["model"].update(pretrained=None, artifacts_dir=str(tmp / "artifacts"))
    cfg["train"].update(device="cpu", epochs=epochs, batch_size=4, num_workers=0)
    path = tmp / "cv.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_train_smoke_writes_no_checkpoint(tmp_path: Path, capsys) -> None:
    cfg_path = synthetic_setup(tmp_path)
    assert train.main(["--config", str(cfg_path), "--smoke"]) == 0
    assert "SMOKE: OK" in capsys.readouterr().out
    assert not (tmp_path / "artifacts" / "best.pt").exists()


def test_train_end_to_end_cpu(tmp_path: Path) -> None:
    cfg_path = synthetic_setup(tmp_path, epochs=2)
    assert train.main(["--config", str(cfg_path)]) == 0
    model, meta = load_checkpoint(tmp_path / "artifacts" / "best.pt")
    assert meta["classes"] == CLASSES and meta["preprocess"]["input_size"] == 224
    assert meta["train_class_counts"] == {"healthy": 8, "stressed": 8} and meta["epoch"] in (1, 2)
    assert meta["val_metrics"]["n"] == 8
    log = list(csv.DictReader(open(tmp_path / "reports" / "training" / "train_log.csv")))
    assert len(log) == 2 and log[0]["best"] == "1"
    summary = json.loads((tmp_path / "reports" / "training" / "training-summary.json").read_text())
    assert summary["best_epoch"] == meta["epoch"] and summary["checkpoint"]["sha256"]
    assert (tmp_path / "artifacts" / "meta.json").is_file() and (tmp_path / "artifacts" / "config.yaml").is_file()


def test_train_refuses_cuda_fallback(tmp_path: Path, monkeypatch) -> None:
    cfg_path = synthetic_setup(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert train.main(["--config", str(cfg_path), "--device", "cuda"]) == 1


def test_read_manifest_rejects_class_id_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "m.csv"
    p.write_text("image_id,path,label,class_id,split\na,x.png,stressed,0,train\n")
    with pytest.raises(ValueError, match="does not match"):
        read_manifest(p, CLASSES)
