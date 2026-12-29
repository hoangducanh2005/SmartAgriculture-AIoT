"""P5: download the published ONNX model (GitHub Release) and verify it — for the Raspberry Pi.

Downloads every file listed under ``model.release.files`` in the config from ``model.release.url``
into ``model.artifacts_dir`` and checks each sha256 against the value pinned in the config
(committed in git). A file is written to a temporary name and only moved into place after its
checksum matches; a file that already exists with the right checksum is kept; an existing file
with a different checksum is left untouched unless ``--force``.

Usage:
    python -m src.cv.fetch_model --config configs/cv.yaml [--force]

Exit codes: 0 = all files present and verified, 1 = download/checksum failure, 2 = config/file conflict.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from src.cv.config import DEFAULT_CONFIG, load_config, repo_path

CHUNK = 1 << 16
TIMEOUT_S = 60


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` (redirects followed; GitHub release assets redirect to a CDN)."""
    req = urllib.request.Request(url, headers={"User-Agent": "smartagri-fetch-model"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, open(dest, "wb") as out:
        while chunk := resp.read(CHUNK):
            out.write(chunk)


def fetch(release: dict[str, Any], target_dir: Path, force: bool = False) -> list[str]:
    """Ensure every pinned file is in ``target_dir`` with the pinned sha256. Returns status lines.

    Raises ``FileExistsError`` for an existing file with another checksum (without ``force``) and
    ``ValueError`` for a downloaded file whose checksum does not match.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    base = str(release["url"]).rstrip("/")
    lines = []
    for name, expected in release["files"].items():
        if "/" in name or name.startswith("."):
            raise ValueError(f"invalid file name in model.release.files: {name!r}")
        dest = target_dir / name
        if dest.exists():
            got = sha256_file(dest)
            if got == expected:
                lines.append(f"ok (already present) {name}")
                continue
            if not force:
                raise FileExistsError(f"{dest} exists with sha256 {got[:12]}… ≠ pinned {expected[:12]}…; "
                                      "use --force to replace it")
        tmp = dest.with_name(f".{name}.part")
        try:
            download(f"{base}/{name}", tmp)
            got = sha256_file(tmp)
            if got != expected:
                raise ValueError(f"{name}: downloaded sha256 {got[:12]}… ≠ pinned {expected[:12]}…")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        lines.append(f"downloaded + verified {name} ({dest.stat().st_size} bytes, sha256 {expected[:12]}…)")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--force", action="store_true", help="replace existing files whose checksum differs")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    release = cfg["model"].get("release")
    if not release or not release.get("files"):
        print("ERROR: model.release (url + files with sha256) missing in the config", file=sys.stderr)
        return 2
    try:
        for line in fetch(release, repo_path(cfg["model"]["artifacts_dir"]), args.force):
            print(line)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:  # urllib errors are OSError subclasses
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("FETCH: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
