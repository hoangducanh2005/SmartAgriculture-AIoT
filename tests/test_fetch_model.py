"""Tests for src/cv/fetch_model.py: SYNTHETIC files served through file:// URLs (no network, no torch)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.cv import fetch_model
from src.cv.config import load_config


def published(tmp: Path, files: dict[str, bytes]) -> dict:
    """Write SYNTHETIC 'release assets' and return a release config pinning their sha256."""
    srv = tmp / "release"
    srv.mkdir()
    for name, data in files.items():
        (srv / name).write_bytes(data)
    return {"url": srv.as_uri(), "files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}


def test_fetch_downloads_verifies_and_is_idempotent(tmp_path: Path) -> None:
    release = published(tmp_path, {"model.onnx": b"onnx-bytes", "model.onnx.json": b"{}"})
    out = tmp_path / "artifacts"
    lines = fetch_model.fetch(release, out)
    assert all(line.startswith("downloaded + verified") for line in lines)
    assert (out / "model.onnx").read_bytes() == b"onnx-bytes"
    assert all(line.startswith("ok (already present)") for line in fetch_model.fetch(release, out))


def test_checksum_mismatch_leaves_no_file(tmp_path: Path) -> None:
    release = published(tmp_path, {"model.onnx": b"onnx-bytes"})
    release["files"]["model.onnx"] = "0" * 64
    out = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="sha256"):
        fetch_model.fetch(release, out)
    assert list(out.iterdir()) == []  # neither the file nor the .part remains


def test_existing_different_file_needs_force(tmp_path: Path) -> None:
    release = published(tmp_path, {"model.onnx": b"published"})
    out = tmp_path / "artifacts"
    out.mkdir()
    (out / "model.onnx").write_bytes(b"local experiment")
    with pytest.raises(FileExistsError, match="--force"):
        fetch_model.fetch(release, out)
    assert (out / "model.onnx").read_bytes() == b"local experiment"
    fetch_model.fetch(release, out, force=True)
    assert (out / "model.onnx").read_bytes() == b"published"


def test_rejects_path_like_names(tmp_path: Path) -> None:
    release = published(tmp_path, {"model.onnx": b"x"})
    release["files"] = {"../evil": "0" * 64}
    with pytest.raises(ValueError, match="invalid file name"):
        fetch_model.fetch(release, tmp_path / "artifacts")


def test_repo_config_pins_the_exported_model() -> None:
    cfg = load_config()
    files = cfg["model"]["release"]["files"]
    assert set(files) == {"model.onnx", "model.onnx.json"} and all(len(v) == 64 for v in files.values())
    local = Path(cfg["model"]["artifacts_dir"])
    local = local if local.is_absolute() else Path(__file__).resolve().parents[1] / local
    if (local / "model.onnx").is_file():  # training machine: the pin must match the exported file
        assert fetch_model.sha256_file(local / "model.onnx") == files["model.onnx"]
        assert fetch_model.sha256_file(local / "model.onnx.json") == files["model.onnx.json"]
