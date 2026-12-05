"""Image decoding checks and perceptual hashes (pure functions, Pillow + NumPy).

* ``inspect_image`` fully decodes an image (truncated/corrupt files fail),
  records real format/mode/size/EXIF orientation and computes sha256 of the
  file bytes plus 64-bit pHash and dHash of the stored pixels.
* ``near_duplicate_pairs`` lists candidate pairs by Hamming distance. A
  candidate is NOT a confirmed duplicate: it needs visual review.
"""

from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

EXIF_ORIENTATION_TAG = 0x0112
# Orientations that swap width/height when the EXIF transform is applied.
EXIF_TRANSPOSING = {5, 6, 7, 8}
EXT_TO_FORMAT = {
    "jpg": "JPEG", "jpeg": "JPEG", "jpe": "JPEG", "png": "PNG", "bmp": "BMP",
    "gif": "GIF", "webp": "WEBP", "tif": "TIFF", "tiff": "TIFF",
}


@dataclass
class ImageInfo:
    name: str
    sha256: str
    size_bytes: int
    ok: bool
    error: str | None = None
    format: str | None = None
    mode: str | None = None
    width: int | None = None
    height: int | None = None
    exif_orientation: int | None = None
    n_frames: int = 1
    warnings: list[str] = field(default_factory=list)
    phash: int | None = None
    dhash: int | None = None


def normalized_extension(name: str) -> str:
    """Lower-case extension with any URL query string removed (``a.jpg?w=3`` -> ``jpg``)."""
    base = name.rsplit("/", 1)[-1]
    if "." not in base:
        return ""
    return base.rsplit(".", 1)[1].split("?", 1)[0].lower()


def extension_matches_format(name: str, fmt: str | None) -> bool | None:
    """``None`` if the extension is unknown/absent, else whether it matches the decoded format."""
    expected = EXT_TO_FORMAT.get(normalized_extension(name))
    if expected is None or fmt is None:
        return None
    return expected == fmt


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for b in bits.flatten():
        value = (value << 1) | int(bool(b))
    return value


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] /= np.sqrt(2.0)
    return m


_DCT32 = _dct_matrix(32)


def phash(gray: Image.Image) -> int:
    """64-bit DCT perceptual hash (32x32 -> top-left 8x8 vs median)."""
    a = np.asarray(gray.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT32 @ a @ _DCT32.T)[:8, :8]
    return _bits_to_int(low > np.median(low))


def dhash(gray: Image.Image) -> int:
    """64-bit difference hash (9x8, horizontal gradient sign)."""
    a = np.asarray(gray.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return _bits_to_int(a[:, 1:] > a[:, :-1])


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_image(path: Path, data: bytes | None = None) -> ImageInfo:
    """Fully decode ``path`` (or the given bytes) and collect metadata + hashes."""
    if data is None:
        data = path.read_bytes()
    info = ImageInfo(name=path.name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), ok=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with Image.open(io.BytesIO(data)) as im:
                info.format = im.format
                info.mode = im.mode
                info.width, info.height = im.size
                info.n_frames = int(getattr(im, "n_frames", 1))
                info.exif_orientation = im.getexif().get(EXIF_ORIENTATION_TAG)
                im.load()  # full decode: raises on truncated/corrupt data
                gray = im.convert("L")
                info.phash = phash(gray)
                info.dhash = dhash(gray)
                info.ok = True
        except Exception as exc:  # any decoder failure is a reportable finding
            info.error = f"{type(exc).__name__}: {exc}"
    info.warnings = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    return info


def near_duplicate_pairs(hashes: Sequence[int], max_distance: int) -> list[tuple[int, int, int]]:
    """All index pairs (i<j) whose 64-bit hashes differ in <= ``max_distance`` bits."""
    arr = np.array(hashes, dtype=np.uint64)
    out: list[tuple[int, int, int]] = []
    for i in range(len(arr) - 1):
        d = np.bitwise_count(arr[i + 1:] ^ arr[i])
        for j in np.nonzero(d <= max_distance)[0]:
            out.append((i, i + 1 + int(j), int(d[j])))
    return out


def distance_histogram(hashes: Sequence[int], max_distance: int) -> list[int]:
    """Number of pairs at each Hamming distance 0..max_distance."""
    arr = np.array(hashes, dtype=np.uint64)
    hist = np.zeros(max_distance + 1, dtype=np.int64)
    for i in range(len(arr) - 1):
        d = np.bitwise_count(arr[i + 1:] ^ arr[i])
        hist += np.bincount(d[d <= max_distance].astype(np.int64), minlength=max_distance + 1)
    return [int(x) for x in hist]
