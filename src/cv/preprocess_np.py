"""Torch-free preprocessing (Pillow + NumPy), shared by the PyTorch and ONNX Runtime paths.

``to_input_array`` reproduces ``src.cv.preprocess.Preprocess`` exactly: RGB -> letterbox to
``input_size`` (aspect ratio kept, mean-colour padding) -> /255 -> ImageNet normalisation, as a
float32 array [3, H, W]. Keeping ``letterbox`` here means both paths use one implementation, and
the Raspberry Pi needs no torch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def mean_fill(mean: list[float]) -> tuple[int, int, int]:
    return tuple(int(round(m * 255)) for m in mean)  # type: ignore[return-value]


def letterbox(img: Image.Image, size: int, fill: tuple[int, int, int]) -> Image.Image:
    """Scale so the longer side equals ``size`` (bilinear), then centre-pad to ``size`` x ``size``."""
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    if (nw, nh) == (size, size):
        return resized
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def to_input_array(img: Image.Image, pre: dict[str, Any]) -> np.ndarray:
    """PIL image (any mode) -> float32 [3, size, size], ImageNet-normalised (same maths as Preprocess)."""
    size = int(pre["input_size"])
    mean = np.asarray(pre["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(pre["std"], dtype=np.float32)[:, None, None]
    boxed = letterbox(img.convert("RGB"), size, mean_fill(list(pre["mean"])))
    x = np.asarray(boxed, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
    return (x - mean) / std


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - logits.max()
    e = np.exp(z)
    return e / e.sum()
