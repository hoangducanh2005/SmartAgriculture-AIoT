"""Tests for src/cv/prepare.py, src/cv/download.py and src/cv/config.py.

All data is SYNTHETIC (random smooth images written to a tmp parquet); no network, no GPU.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from src.cv import download, prepare
from src.cv.config import ConfigError, load_config

IMG_STRUCT = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def png(seed: int, shift: int = 0) -> bytes:
    """SYNTHETIC 120x120 smooth random RGB image; ``shift`` adds a small brightness offset."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 230, size=(5, 5, 3), dtype=np.uint8)
    arr = np.asarray(Image.fromarray(small).resize((120, 120), Image.Resampling.BICUBIC), dtype=np.int16)
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr + shift, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def name(tray: int, patch: int, ts: int = 1652682665) -> str:
    """SYNTHETIC filename in the AGM-HS pattern; ``tray`` sets the position key C1_L1_T1_Tr<tray>."""
    return f"MLZ1_1_2_MLZ1_C1_L1_T1_Tr{tray}_{ts}_{patch}.jpg"


def synthetic_rows() -> list[dict]:
    """2 crops x 2 labels x 12 distinct images (one tray position each, except trays 900/901
    holding 2 patches) + planted defects (indices noted below)."""
    rows, seed = [], 0
    for crop in ("crop_a", "crop_b"):
        for label in ("healthy", "stressed"):
            for _ in range(12):
                rows.append({"image": png(seed), "crop_type": crop, "label": label, "path": name(seed, 0)})
                seed += 1
    rows[2]["path"], rows[3]["path"] = name(900, 0), name(900, 1, ts=1652769065)  # same tray, two days
    rows[30]["path"], rows[31]["path"] = name(901, 0), name(901, 1)
    base = len(rows)  # 48
    planted = [
        (rows[0]["image"], "crop_a", "healthy", name(0, 1)),               # 48: exact dup of 0
        (png(500), "crop_b", "healthy", name(500, 0)),                     # 49: conflict pair
        (png(500), "crop_b", "stressed", name(501, 0)),                    # 50: conflict pair
        (png(1, shift=2), "crop_a", "healthy", name(600, 0)),              # 51: near dup of 1
        (b"\x89PNG\r\n\x1a\n-truncated", "crop_a", "healthy", name(700, 0)),  # 52: broken
    ]
    rows += [{"image": i, "crop_type": c, "label": lb, "path": n} for i, c, lb, n in planted]
    assert len(rows) == base + 5
    return rows


def write_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "image": pa.array([{"bytes": r["image"], "path": r.get("path")} for r in rows], type=IMG_STRUCT),
        "mask": pa.array([{"bytes": b"not-read", "path": None} for _ in rows], type=IMG_STRUCT),
        "crop_type": pa.array([r["crop_type"] for r in rows], type=pa.string()),
        "label": pa.array([r["label"] for r in rows], type=pa.string()),
    })
    pq.write_table(table, path)


def make_config(tmp: Path, rows: list[dict]) -> Path:
    parquet_rel = "data/train-0.parquet"
    parquet = tmp / "raw" / parquet_rel
    write_parquet(parquet, rows)
    cfg = {
        "seed": 42,
        "classes": ["healthy", "stressed"],
        "dataset": {
            "name": "agm_hs", "hf_repo": "synthetic/none", "revision": "0" * 40,
            "parquet_file": parquet_rel, "parquet_sha256": download.sha256_file(parquet),
            "parquet_size": parquet.stat().st_size,
            "raw_dir": str(tmp / "raw"), "processed_dir": str(tmp / "processed"),
            "manifest": str(tmp / "manifests" / "agm_hs.csv"),
            "provenance": str(tmp / "manifests" / "agm_hs.provenance.json"),
            "expected": {"total": len(rows)},
        },
        "split": {"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "phash_max_distance": 4,
                  "source_group_regex": load_config()["split"]["source_group_regex"]},
        "reports_dir": str(tmp / "reports"),
    }
    path = tmp / "cv.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- pure functions


def test_stratified_group_split_keeps_groups_whole_and_near_ratios() -> None:
    rng = np.random.default_rng(0)
    groups = [(f"g{s}_{i}", f"stratum{s}", int(rng.integers(1, 4))) for s in range(2) for i in range(200)]
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    a = prepare.stratified_group_split(groups, ratios, seed=42)
    assert set(a) == {g for g, _, _ in groups}
    assert a == prepare.stratified_group_split(groups, ratios, seed=42)  # deterministic
    assert a != prepare.stratified_group_split(groups, ratios, seed=7)
    for s in range(2):
        sizes = Counter()
        for gid, stratum, size in groups:
            if stratum == f"stratum{s}":
                sizes[a[gid]] += size
        total = sum(sizes.values())
        for k, r in ratios.items():
            assert abs(sizes[k] / total - r) < 0.02


def test_check_fields_refuses_unknown_label_and_missing_crop() -> None:
    rows = [{"image": {"bytes": png(0)}, "crop_type": "c", "label": "wilted"},
            {"image": {"bytes": png(1)}, "crop_type": None, "label": "healthy"}]
    samples = prepare.inspect_rows(rows, "x")
    with pytest.raises(prepare.InputError, match="wilted.*1 rows without crop_type"):
        prepare.check_fields(samples, ["healthy", "stressed"])


def as_hf_rows(rows: list[dict]) -> list[dict]:
    return [{"image": {"bytes": r["image"], "path": r["path"]}, "crop_type": r["crop_type"], "label": r["label"]}
            for r in rows]


def test_mark_exclusions_and_grouping() -> None:
    samples = prepare.inspect_rows(as_hf_rows(synthetic_rows()), "agm_hs")
    prepare.assign_source_keys(samples, load_config()["split"]["source_group_regex"])
    stats = prepare.mark_exclusions(samples)
    reasons = {s.source_index: s.exclude_reason for s in samples if not s.kept}
    assert reasons == {48: "exact_duplicate_of:agm_hs_00000", 49: "duplicate_label_conflict",
                       50: "duplicate_label_conflict", 52: "decode_error"}
    assert stats["exact_groups"] == 2 and stats["label_conflict_images"] == 2
    kept = [s for s in samples if s.kept]
    pairs = prepare.assign_groups(kept, max_distance=4)
    by_idx = {s.source_index: s for s in kept}
    assert by_idx[51].group_id == by_idx[1].group_id == "g_agm_hs_00001"       # near duplicate
    assert by_idx[3].group_id == by_idx[2].group_id and by_idx[2].source_key == "C1_L1_T1_Tr900"  # same tray
    assert by_idx[31].group_id == by_idx[30].group_id != by_idx[29].group_id
    assert {(a.source_index, b.source_index) for a, b, _ in pairs} == {(1, 51)}


def test_assign_source_keys_refuses_unmatched_names() -> None:
    rows = synthetic_rows()[:3]
    rows[1]["path"] = "IMG_0001.jpg"
    samples = prepare.inspect_rows(as_hf_rows(rows), "agm_hs")
    with pytest.raises(prepare.InputError, match="1 image names do not match"):
        prepare.assign_source_keys(samples, load_config()["split"]["source_group_regex"])


# ----------------------------------------------------------------------------- end to end


def test_prepare_end_to_end(tmp_path: Path) -> None:
    rows = synthetic_rows()
    cfg_path = make_config(tmp_path, rows)
    assert prepare.main(["--config", str(cfg_path)]) == 0

    manifest_path = tmp_path / "manifests" / "agm_hs.csv"
    m = read_manifest(manifest_path)
    assert list(m[0]) == prepare.MANIFEST_COLUMNS
    assert len(m) == len(rows) - 4
    assert {r["source_index"] for r in m}.isdisjoint({"48", "49", "50", "52"})
    by_idx = {r["source_index"]: r for r in m}
    assert by_idx["51"]["split"] == by_idx["1"]["split"] and by_idx["51"]["group_id"] == by_idx["1"]["group_id"]
    assert by_idx["3"]["split"] == by_idx["2"]["split"]
    assert all(r["class_id"] == str(["healthy", "stressed"].index(r["label"])) for r in m)
    for r in m:  # exported bytes are the raw bytes, unchanged
        assert Path(r["path"]).read_bytes() == rows[int(r["source_index"])]["image"]

    stats = json.loads((tmp_path / "reports" / "data-stats.json").read_text())
    assert all(c["ok"] for c in stats["checks"])
    assert stats["excluded"] == {"exact_duplicate_of": 1, "duplicate_label_conflict": 2, "decode_error": 1}
    assert "mask" in stats["raw"]["columns_in_file"] and "mask" not in stats["raw"]["columns_read"]
    assert (tmp_path / "reports" / "data-audit.md").read_text().count("| PASS |") == len(stats["checks"])
    assert (tmp_path / "reports" / "previews" / "samples_healthy.jpg").is_file()

    first = manifest_path.read_bytes()
    assert prepare.main(["--config", str(cfg_path), "--clean", "--no-previews"]) == 0
    assert manifest_path.read_bytes() == first  # reproducible


def test_validate_detects_group_and_near_duplicate_leakage(tmp_path: Path) -> None:
    rows = as_hf_rows(synthetic_rows())
    samples = prepare.inspect_rows(rows, "agm_hs")
    prepare.assign_source_keys(samples, load_config()["split"]["source_group_regex"])
    prepare.mark_exclusions(samples)
    kept = [s for s in samples if s.kept]
    pairs = prepare.assign_groups(kept, 4)
    split = prepare.stratified_group_split(prepare.group_strata(kept), {"train": .7, "val": .15, "test": .15}, 42)
    for s in kept:
        s.split = split[s.group_id]
    paths = prepare.export_images(kept, rows, tmp_path / "images", clean=False)
    m = prepare.manifest_rows(kept, paths, ["healthy", "stressed"])
    leak = next(r for r in m if r["source_index"] == 51)  # near-dup of 1, same group
    leak["split"] = "test" if leak["split"] != "test" else "val"
    failed = {c["name"] for c in prepare.validate(m, samples, pairs, ["healthy", "stressed"], tmp_path / "images")
              if not c["ok"]}
    assert failed == {"each group_id in exactly one split", "no near-duplicate pair across splits"}


def test_prepare_flags_stale_files(tmp_path: Path) -> None:
    cfg_path = make_config(tmp_path, synthetic_rows())
    stale = tmp_path / "processed" / "images" / "agm_hs_99999.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(png(9))
    assert prepare.main(["--config", str(cfg_path), "--no-previews"]) == 1
    assert prepare.main(["--config", str(cfg_path), "--no-previews", "--clean"]) == 0


def test_prepare_rejects_unknown_label_and_tampered_raw(tmp_path: Path) -> None:
    rows = synthetic_rows()
    rows[3]["label"] = "unknown"
    cfg_path = make_config(tmp_path, rows)
    assert prepare.main(["--config", str(cfg_path), "--no-previews"]) == 2
    assert not (tmp_path / "manifests" / "agm_hs.csv").exists()

    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["dataset"]["parquet_sha256"] = "0" * 64
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert prepare.main(["--config", str(cfg_path), "--no-previews"]) == 2


# ----------------------------------------------------------------------------- download / config


def test_download_verifies_existing_files_offline(tmp_path: Path) -> None:
    cfg_path = make_config(tmp_path, synthetic_rows())
    (tmp_path / "raw" / "README.md").write_text("---\nlicense: cc\n---\n# card\n", encoding="utf-8")
    assert download.main(["--config", str(cfg_path)]) == 0  # both files present -> no network call
    prov = json.loads((tmp_path / "manifests" / "agm_hs.provenance.json").read_text())
    assert prov["license_on_card"] == "cc" and prov["files"][0]["sha256"] == yaml.safe_load(
        cfg_path.read_text())["dataset"]["parquet_sha256"]


def test_download_refuses_to_overwrite_modified_raw(tmp_path: Path) -> None:
    cfg_path = make_config(tmp_path, synthetic_rows())
    parquet = tmp_path / "raw" / "data" / "train-0.parquet"
    parquet.write_bytes(parquet.read_bytes() + b"x")
    before = parquet.read_bytes()
    assert download.main(["--config", str(cfg_path)]) == 1
    assert parquet.read_bytes() == before


@pytest.mark.parametrize("text,expected", [("---\nlicense: cc\n---\n", "cc"), ("# no front matter\n", None),
                                           ("---\ntags: [a]\n---\nlicense: mit\n", None)])
def test_card_license(text: str, expected: str | None) -> None:
    assert download.card_license(text) == expected


def test_repo_config_is_valid_and_rejects_reordered_classes(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg["classes"] == ["healthy", "stressed"] and cfg["seed"] == 42
    cfg["classes"] = ["stressed", "healthy"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="classes"):
        load_config(bad)
