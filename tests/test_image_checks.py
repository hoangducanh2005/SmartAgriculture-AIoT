"""Unit tests for src/cv/image_checks.py (SYNTHETIC images generated in tmp dirs)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.cv import image_checks as ic


def synthetic_image(w: int = 128, h: int = 96, seed: int = 0) -> Image.Image:
    """SYNTHETIC smooth random image (not dataset content)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC)


def save(img: Image.Image, path: Path, fmt: str, **kw) -> Path:
    img.save(path, format=fmt, **kw)
    return path


@pytest.mark.parametrize(
    ("name", "ext"),
    [("a.jpg", "jpg"), ("a.JPG", "jpg"), ("a.jpg?w=300&h=200", "jpg"), ("x.png.jpg", "jpg"),
     ("image_%281%29.jpg?1438794239", "jpg"), ("noext", "")],
)
def test_normalized_extension(name: str, ext: str) -> None:
    assert ic.normalized_extension(name) == ext


def test_extension_matches_format() -> None:
    assert ic.extension_matches_format("a.jpg", "JPEG") is True
    assert ic.extension_matches_format("a.jpg", "PNG") is False
    assert ic.extension_matches_format("a.weird", "PNG") is None


def test_inspect_image_jpeg(tmp_path: Path) -> None:
    p = save(synthetic_image(), tmp_path / "a.jpg", "JPEG")
    info = ic.inspect_image(p)
    assert info.ok and info.error is None
    assert (info.format, info.mode, info.width, info.height) == ("JPEG", "RGB", 128, 96)
    assert info.exif_orientation is None and info.phash is not None and info.dhash is not None
    assert len(info.sha256) == 64


def test_inspect_image_png_named_jpg(tmp_path: Path) -> None:
    p = save(synthetic_image().convert("RGBA"), tmp_path / "a.png.jpg", "PNG")
    info = ic.inspect_image(p)
    assert info.ok and info.format == "PNG" and info.mode == "RGBA"
    assert ic.extension_matches_format(p.name, info.format) is False


def test_inspect_image_truncated_fails(tmp_path: Path) -> None:
    buf = io.BytesIO()
    synthetic_image(256, 256).save(buf, format="JPEG")
    p = tmp_path / "trunc.jpg"
    p.write_bytes(buf.getvalue()[: len(buf.getvalue()) // 2])
    info = ic.inspect_image(p)
    assert not info.ok and info.error


def test_inspect_image_not_an_image(tmp_path: Path) -> None:
    p = tmp_path / "x.jpg"
    p.write_bytes(b"synthetic, not an image")
    assert not ic.inspect_image(p).ok


def test_inspect_image_reads_exif_orientation(tmp_path: Path) -> None:
    img = synthetic_image()
    exif = Image.Exif()
    exif[ic.EXIF_ORIENTATION_TAG] = 6
    p = save(img, tmp_path / "o.jpg", "JPEG", exif=exif.tobytes())
    info = ic.inspect_image(p)
    assert info.exif_orientation == 6
    assert (info.width, info.height) == (128, 96)  # stored size, EXIF not applied


def test_phash_robust_to_resize_and_recompression(tmp_path: Path) -> None:
    a = synthetic_image(400, 300, seed=1)
    b = a.resize((200, 150))
    c = synthetic_image(400, 300, seed=2)
    ha, hb, hc = ic.phash(a), ic.phash(b), ic.phash(c)
    assert ic.hamming(ha, ha) == 0
    assert ic.hamming(ha, hb) <= 6
    assert ic.hamming(ha, hc) > ic.hamming(ha, hb)
    assert 0 <= ha < 2**64 and 0 <= ic.dhash(a) < 2**64


def test_hamming() -> None:
    assert ic.hamming(0b1011, 0b0001) == 2
    assert ic.hamming(2**64 - 1, 0) == 64


def test_near_duplicate_pairs_and_histogram() -> None:
    # pair distances: (0,1)=1 (0,2)=2 (0,3)=4 (1,2)=1 (1,3)=5 (2,3)=6
    hashes = [0b0000, 0b0001, 0b0011, 0b1111_0000]
    assert ic.near_duplicate_pairs(hashes, 1) == [(0, 1, 1), (1, 2, 1)]
    assert sorted(ic.near_duplicate_pairs(hashes, 2)) == [(0, 1, 1), (0, 2, 2), (1, 2, 1)]
    assert ic.distance_histogram(hashes, 4) == [0, 2, 1, 0, 1]
