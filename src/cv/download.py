"""P1: download AGM-HS at the pinned revision and record provenance.

Fetches exactly two files from the Hugging Face dataset repo at ``dataset.revision``:
the data parquet and the dataset card (README.md, for license/citation). Nothing
else is downloaded, so no third-party code ends up on disk. The parquet must match
``dataset.parquet_sha256``; an existing raw file with another checksum is never
overwritten (raw data is immutable).

Usage:
    python -m src.cv.download --config configs/cv.yaml

Exit codes: 0 = raw data present and verified, 1 = verification failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from src.cv.config import DEFAULT_CONFIG, REPO_ROOT, load_config, repo_path

CARD_FILE = "README.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_license(card_text: str) -> str | None:
    """``license:`` value from the YAML front matter of a dataset card, if any."""
    lines = card_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip() or None
    return None


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def download(ds: dict[str, Any], raw_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    for filename in (ds["parquet_file"], CARD_FILE):
        if (raw_dir / filename).exists():
            continue
        hf_hub_download(
            repo_id=ds["hf_repo"], repo_type="dataset", revision=ds["revision"],
            filename=filename, local_dir=raw_dir,
        )
        print(f"downloaded {filename} @ {ds['revision'][:12]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    raw_dir = repo_path(ds["raw_dir"])
    parquet = raw_dir / ds["parquet_file"]

    if parquet.exists() and sha256_file(parquet) != ds["parquet_sha256"]:
        print(f"ERROR: {_rel(parquet)} exists but its sha256 differs from the pinned value; "
              "raw data is immutable, refusing to overwrite. Inspect it, then remove it manually.", file=sys.stderr)
        return 1
    download(ds, raw_dir)

    digest = sha256_file(parquet)
    size = parquet.stat().st_size
    if digest != ds["parquet_sha256"] or size != ds["parquet_size"]:
        print(f"ERROR: checksum mismatch for {_rel(parquet)}: sha256={digest} size={size}", file=sys.stderr)
        return 1

    card = raw_dir / CARD_FILE
    import huggingface_hub

    provenance = {
        "dataset": ds["name"],
        "source": f"https://huggingface.co/datasets/{ds['hf_repo']}",
        "revision": ds["revision"],
        "license_on_card": card_license(card.read_text(encoding="utf-8")),
        "files": [
            {"path": ds["parquet_file"], "size": size, "sha256": digest, "verified_against": "config parquet_sha256"},
            {"path": CARD_FILE, "size": card.stat().st_size, "sha256": sha256_file(card)},
        ],
        "local_dir": _rel(raw_dir),
        "verified_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "huggingface_hub_version": huggingface_hub.__version__,
        "paper": "https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/html/Sama_A_new_Large_Dataset_and_a_"
                 "Transfer_Learning_Methodology_for_ICCVW_2023_paper.html",
    }
    out = repo_path(ds["provenance"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFY: OK sha256={digest[:16]}... size={size}; provenance -> {_rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
