"""Tests for P5: torch-free preprocessing, ONNX export/engine, ONNX-backed API.

* Parts marked "laptop" need torch + onnx and are skipped on the Raspberry Pi.
* Parts marked "real model" need artifacts/<model>/model.onnx (+ the processed test images for the
  reference check): on the Pi they run after model.onnx is copied and download/prepare have run.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.app import create_app  # noqa: E402
from src.cv.config import REPO_ROOT, load_config, repo_path  # noqa: E402
from src.cv.predict import OnnxEngine, Predictor, resolve_backend  # noqa: E402
from src.cv.preprocess_np import to_input_array  # noqa: E402

CFG = load_config()
ARTIFACTS = repo_path(CFG["model"]["artifacts_dir"])
REAL_ONNX = ARTIFACTS / "model.onnx"
REFERENCE = REPO_ROOT / "reports" / "cv" / "pi" / "onnx_reference_test.csv"


def noise_image(w: int, h: int, seed: int = 0, mode: str = "RGB") -> Image.Image:
    """SYNTHETIC image."""
    arr = np.random.default_rng(seed).integers(20, 220, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr).convert(mode)


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


# ----------------------------------------------------------------------------- no model needed


def test_backend_resolution(monkeypatch) -> None:
    monkeypatch.delenv("SMARTAGRI_INFERENCE_BACKEND", raising=False)
    inf = {"backend": "torch"}
    assert resolve_backend(inf) == "torch"
    monkeypatch.setenv("SMARTAGRI_INFERENCE_BACKEND", "onnx")
    assert resolve_backend(inf) == "onnx"
    assert resolve_backend(inf, "torch") == "torch"  # explicit argument wins
    monkeypatch.delenv("SMARTAGRI_INFERENCE_BACKEND")
    with pytest.raises(ValueError):
        resolve_backend({"backend": "tflite"})


def test_onnx_engine_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export_onnx"):
        OnnxEngine(tmp_path / "model.onnx")


# ----------------------------------------------------------------------------- laptop (torch + onnx)


@pytest.mark.parametrize("size,mode", [((120, 120), "RGB"), ((800, 600), "RGB"), ((300, 500), "L")])
def test_numpy_preprocess_equals_torch_preprocess(size: tuple[int, int], mode: str) -> None:
    pytest.importorskip("torch")
    from src.cv.preprocess import Preprocess

    img = noise_image(*size, mode=mode)
    np.testing.assert_allclose(Preprocess(CFG["preprocess"])(img).numpy(), to_input_array(img, CFG["preprocess"]),
                               rtol=0, atol=1e-6)


def test_export_engine_roundtrip_and_integrity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from src.cv.export_onnx import export_model, write_meta
    from src.cv.model import build_model, save_checkpoint

    torch.manual_seed(0)
    model = build_model(2, None).eval()
    meta = {"model_version": "tiny", "classes": ["healthy", "stressed"], "preprocess": CFG["preprocess"]}
    ckpt, onnx_path = tmp_path / "best.pt", tmp_path / "model.onnx"
    save_checkpoint(ckpt, model, meta)
    export_model(model, onnx_path, CFG["preprocess"]["input_size"])
    write_meta(onnx_path, meta, ckpt)

    engine = OnnxEngine(onnx_path)
    from src.cv.preprocess import Preprocess

    for seed in range(3):
        img = noise_image(160, 120, seed)
        with torch.no_grad():
            ref = torch.softmax(model(Preprocess(CFG["preprocess"])(img).unsqueeze(0)), dim=1)[0].numpy()
        np.testing.assert_allclose(engine.infer(img), ref, atol=1e-4)

    onnx_path.write_bytes(onnx_path.read_bytes() + b"\0")  # truncated/altered copy must be refused
    with pytest.raises(ValueError, match="sha256"):
        OnnxEngine(onnx_path)


# ----------------------------------------------------------------------------- real model (laptop or Pi)


needs_real_model = pytest.mark.skipif(not REAL_ONNX.is_file(), reason="model.onnx not exported/copied")


@needs_real_model
def test_real_onnx_matches_laptop_reference() -> None:
    manifest = repo_path(CFG["dataset"]["manifest"])
    if not (REFERENCE.is_file() and manifest.is_file()):
        pytest.skip("reference or manifest missing")
    paths = {r["image_id"]: repo_path(r["path"]) for r in csv.DictReader(open(manifest)) if r["split"] == "test"}
    ref = list(csv.DictReader(open(REFERENCE)))[:60]
    if not all(paths[r["image_id"]].is_file() for r in ref):
        pytest.skip("processed test images missing (run src.cv.download + src.cv.prepare)")
    p = Predictor.from_config(CFG, backend="onnx")
    for r in ref:
        probs = p.predict_bytes(paths[r["image_id"]].read_bytes()).probabilities
        for c in p.classes:
            assert abs(probs[c] - float(r[f"p_{c}"])) <= 1e-3, r["image_id"]


@needs_real_model
def test_api_runs_on_onnx_backend() -> None:
    with TestClient(create_app(predictor=Predictor.from_config(CFG, backend="onnx"), api_key="")) as c:
        health = c.get("/api/health").json()
        assert "onnxruntime" in health["device"]
        r = c.post("/api/cv/predict", files={"image": ("a.jpg", jpeg(noise_image(800, 600)), "image/jpeg")},
                   data={"plant_id": "pot1"})
        assert r.status_code == 200 and r.json()["class"] in ("healthy", "stressed", "unknown")
        black = jpeg(Image.new("RGB", (320, 240)))
        assert c.post("/api/cv/predict", files={"image": ("b.jpg", black, "image/jpeg")}).status_code == 400
