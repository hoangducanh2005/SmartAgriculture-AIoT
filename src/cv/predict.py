"""P4: single-image inference (pure CV: no HTTP, no IoT, no device control).

``Predictor`` loads the model once and turns image bytes into a prediction:
decode (JPEG/PNG only, size-guarded) -> EXIF orientation -> ROI crop -> quality check ->
the model's own preprocessing -> softmax -> confidence threshold (below -> ``unknown``).
Images that cannot be judged raise ``ImageRejected`` with an HTTP-style status code.

Two engines run the network: ``TorchEngine`` (best.pt; laptop) and ``OnnxEngine`` (model.onnx via
ONNX Runtime; Raspberry Pi 4). torch is imported only by ``TorchEngine``, so this module and the
API work on a machine without torch. Backend: ``inference.backend`` in the config, overridden by
the env var SMARTAGRI_INFERENCE_BACKEND or ``--backend``.

Usage:
    python -m src.cv.predict --config configs/cv.yaml --image path/to/image.jpg [--plant-id pot1] [--backend onnx]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import threading
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from src.cv.config import DEFAULT_CONFIG, load_config, repo_path
from src.cv.preprocess_np import mean_fill, softmax, to_input_array

ALLOWED_FORMATS = {"JPEG", "PNG"}
FULL_ROI = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


class ImageRejected(ValueError):
    """The image cannot be judged; ``status_code`` is 400 (bad/unusable), 413 (too large) or 415 (format)."""

    def __init__(self, status_code: int, reason: str) -> None:
        super().__init__(reason)
        self.status_code = status_code
        self.reason = reason


@dataclass
class Prediction:
    status: str                       # "ok" | "uncertain"
    label: str                        # class name, or "unknown" when uncertain
    confidence: float                 # max softmax (not a calibrated probability)
    probabilities: dict[str, float]
    latency_ms: float                 # decode + ROI + preprocessing + model
    model_version: str
    threshold: float
    roi: dict[str, float]

    def to_api(self) -> dict[str, Any]:
        """JSON body of docs/PRD.md §4 (``class`` is a Python keyword, hence ``label`` internally)."""
        d = asdict(self)
        return {"status": d.pop("status"), "class": d.pop("label"), **d}


def validate_roi(roi: dict[str, Any] | None) -> dict[str, float]:
    r = dict(FULL_ROI if roi is None else roi)
    try:
        x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"ROI needs numeric x, y, w, h: {roi}") from exc
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9):
        raise ValueError(f"ROI must lie inside the image in normalised coordinates: {roi}")
    return {"x": x, "y": y, "w": w, "h": h}


def decode_image(data: bytes, max_pixels: int) -> tuple[Image.Image, str]:
    """Fully decode JPEG/PNG bytes into RGB (EXIF orientation applied); returns (image, format)."""
    if not data:
        raise ImageRejected(400, "empty file")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data))
            fmt = im.format
            if fmt not in ALLOWED_FORMATS:
                raise ImageRejected(415, f"unsupported image format {fmt}; send JPEG or PNG")
            if im.width * im.height > max_pixels:
                raise ImageRejected(400, f"image too large: {im.width}x{im.height} px")
            im.load()
            im = ImageOps.exif_transpose(im).convert("RGB")
    except ImageRejected:
        raise
    except Exception as exc:  # Pillow raises many types for corrupt data
        status = 415 if "cannot identify image file" in str(exc) else 400
        raise ImageRejected(status, f"cannot decode image ({type(exc).__name__})") from exc
    return im, fmt


def crop_roi(img: Image.Image, roi: dict[str, float]) -> Image.Image:
    w, h = img.size
    box = (round(roi["x"] * w), round(roi["y"] * h), round((roi["x"] + roi["w"]) * w), round((roi["y"] + roi["h"]) * h))
    return img.crop(box)


def check_quality(crop: Image.Image, q: dict[str, Any]) -> None:
    """Reject only clearly unusable crops: too small, almost uniform, almost black/white."""
    if min(crop.size) < int(q["min_side_px"]):
        raise ImageRejected(400, f"ROI too small: {crop.size[0]}x{crop.size[1]} px (min side {q['min_side_px']})")
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    if gray.std() < float(q["min_gray_std"]):
        raise ImageRejected(400, "ROI is almost uniform (blank frame or covered lens?)")
    if not float(q["min_mean_gray"]) <= gray.mean() <= float(q["max_mean_gray"]):
        raise ImageRejected(400, f"ROI too dark or overexposed (mean gray {gray.mean():.0f})")


class TorchEngine:
    """PyTorch checkpoint (best.pt). Needs torch; used on the laptop."""

    def __init__(self, checkpoint: Path, device: str = "cpu") -> None:
        import torch

        from src.cv.model import load_checkpoint
        from src.cv.preprocess import Preprocess

        self._torch = torch
        self._device = torch.device(device)
        self.model, self.meta = load_checkpoint(checkpoint, self._device)
        self.pre = Preprocess(self.meta["preprocess"])
        self.device_name = f"{self._device} (torch {torch.__version__})"

    def infer(self, crop: Image.Image) -> list[float]:
        x = self.pre(crop).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            return self._torch.softmax(self.model(x), dim=1)[0].cpu().tolist()


class OnnxEngine:
    """ONNX Runtime on CPU (model.onnx + model.onnx.json from src.cv.export_onnx). No torch needed."""

    def __init__(self, model_path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        meta_path = Path(f"{model_path}.json")
        if not model_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"{model_path} or {meta_path.name} missing — run python -m src.cv.export_onnx "
                                    "on the training machine and copy both files")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != self.meta["onnx_sha256"]:
            raise ValueError(f"{model_path.name} sha256 {digest[:12]}… does not match {meta_path.name} "
                             "(incomplete copy or mismatched files)")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.device_name = f"cpu (onnxruntime {ort.__version__}, threads={threads or 'auto'})"

    def infer(self, crop: Image.Image) -> list[float]:
        x = to_input_array(crop, self.meta["preprocess"])[None]
        logits = self.session.run(None, {self.input_name: x})[0][0]
        return softmax(logits).tolist()


def resolve_backend(inference: dict[str, Any], override: str | None = None) -> str:
    backend = override or os.environ.get("SMARTAGRI_INFERENCE_BACKEND") or inference.get("backend", "torch")
    if backend not in ("torch", "onnx"):
        raise ValueError(f"inference backend must be torch or onnx, got {backend!r}")
    return backend


class Predictor:
    """Loads the model once; ``predict_bytes`` is thread-safe."""

    def __init__(self, engine: TorchEngine | OnnxEngine | Path | str, inference: dict[str, Any],
                 device: str = "cpu") -> None:
        if isinstance(engine, (str, Path)):  # a checkpoint path -> PyTorch engine
            engine = TorchEngine(Path(engine), device)
        self.engine = engine
        self.meta = engine.meta
        self.device = engine.device_name
        self.classes: list[str] = list(self.meta["classes"])
        self.threshold = float(inference["confidence_threshold"])
        self.max_pixels = int(inference["max_pixels"])
        self.max_upload_bytes = int(inference["max_upload_bytes"])
        self.quality = dict(inference["quality"])
        self.default_roi = validate_roi(inference.get("roi"))
        self.rois = {str(k): validate_roi(v) for k, v in (inference.get("rois") or {}).items()}
        self._lock = threading.Lock()
        size = int(self.meta["preprocess"]["input_size"])  # warm-up so the first request is not an outlier
        engine.infer(Image.new("RGB", (size, size), mean_fill(list(self.meta["preprocess"]["mean"]))))

    @classmethod
    def from_config(cls, cfg: dict[str, Any], device: str | None = None, backend: str | None = None) -> "Predictor":
        inf = cfg["inference"]
        artifacts = repo_path(cfg["model"]["artifacts_dir"])
        if resolve_backend(inf, backend) == "onnx":
            engine: TorchEngine | OnnxEngine = OnnxEngine(artifacts / "model.onnx", int(inf.get("onnx_threads", 0)))
        else:
            engine = TorchEngine(artifacts / "best.pt", device or inf.get("device", "cpu"))
        return cls(engine, inf)

    @property
    def model_version(self) -> str:
        return str(self.meta["model_version"])

    def roi_for(self, plant_id: str | None) -> dict[str, float]:
        return self.rois.get(plant_id or "", self.default_roi)

    def predict_bytes(self, data: bytes, plant_id: str | None = None) -> Prediction:
        t0 = time.perf_counter()
        img, _ = decode_image(data, self.max_pixels)
        roi = self.roi_for(plant_id)
        crop = crop_roi(img, roi)
        check_quality(crop, self.quality)
        with self._lock:
            probs = self.engine.infer(crop)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        ok = conf >= self.threshold
        return Prediction(
            status="ok" if ok else "uncertain", label=self.classes[idx] if ok else "unknown",
            confidence=round(conf, 4), probabilities={c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            latency_ms=round((time.perf_counter() - t0) * 1000, 2), model_version=self.model_version,
            threshold=self.threshold, roi=roi,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--plant-id", help="selects inference.rois.<plant-id> if configured")
    parser.add_argument("--device", help="override inference.device (torch backend)")
    parser.add_argument("--backend", choices=["torch", "onnx"], help="override inference.backend")
    args = parser.parse_args(argv)
    predictor = Predictor.from_config(load_config(args.config), args.device, args.backend)
    try:
        result = predictor.predict_bytes(args.image.read_bytes(), args.plant_id).to_api()
    except ImageRejected as exc:
        print(json.dumps({"status": "error", "http_status": exc.status_code, "detail": exc.reason}))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
