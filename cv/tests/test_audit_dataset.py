"""End-to-end test of cv/scripts/audit_dataset.py on a SYNTHETIC mini PlantDoc-like dataset.

Planted defects (all synthetic): CSV/XML conflict, XML-only image with a wrong
<filename> field, unannotated image, size mismatch, out-of-bounds box, EXIF
rotated annotation frame, exact TRAIN/TEST duplicate. The test asserts that
each one is detected, and that tampering with raw data aborts the audit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import audit_dataset as ad
import make_raw_manifest as mrm

HEADER = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]


def _img(path: Path, w: int, h: int, seed: int, exif_orientation: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, size=(5, 7, 3), dtype=np.uint8)).resize((w, h))
    kw = {}
    if exif_orientation is not None:
        ex = Image.Exif()
        ex[0x0112] = exif_orientation
        kw["exif"] = ex.tobytes()
    im.save(path, format="JPEG", **kw)


def _xml(path: Path, filename: str, w: int, h: int, objs: list[tuple]) -> None:
    o = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
                f"<ymax>{d}</ymax></bndbox></object>" for n, a, b, c, d in objs)
    path.write_text(f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height>"
                    f"</size>{o}</annotation>", encoding="utf-8")


@pytest.fixture()
def synthetic_raw(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    (raw / "TRAIN").mkdir(parents=True)
    (raw / "TEST").mkdir()
    tr, te = raw / "TRAIN", raw / "TEST"
    train_rows: list[list] = []
    test_rows: list[list] = []

    def add(split_dir: Path, rows: list[list], name: str, w: int, h: int, objs: list[tuple], seed: int,
            *, xml: bool = True, csv_objs: list[tuple] | None = None, xml_filename: str | None = None,
            declared: tuple[int, int] | None = None, exif: int | None = None) -> None:
        _img(split_dir / name, w, h, seed, exif)
        dw, dh = declared or (w, h)
        if xml:
            _xml(split_dir / (name.rsplit(".", 1)[0] + ".xml"), xml_filename or name, dw, dh, objs)
        for o in (objs if csv_objs is None else csv_objs):
            rows.append([xml_filename or name, dw, dh, *o])

    add(tr, train_rows, "ok1.jpg", 120, 80, [("Tomato leaf", 1, 1, 50, 40)], 1)
    add(tr, train_rows, "ok2.jpg", 120, 80, [("Apple leaf", 10, 10, 60, 60), ("Tomato leaf", 2, 2, 20, 20)], 2)
    add(tr, train_rows, "conflict.jpg", 120, 80, [("Tomato leaf", 1, 1, 50, 40)], 3,
        csv_objs=[("Tomato leaf", 1, 1, 50, 40), ("Tomato leaf", 5, 5, 9, 9)])
    add(tr, train_rows, "web.jpg?w=60&h=40", 60, 40, [("Tomato leaf", 1, 1, 50, 30)], 4, xml_filename="web.jpg")
    _img(tr / "nolabel.jpg", 50, 50, 5)
    add(tr, train_rows, "scaled.jpg", 60, 40, [("Tomato leaf", 10, 10, 110, 70)], 6, declared=(120, 80))
    add(tr, train_rows, "oob.jpg", 120, 80, [("Tomato leaf", 0, 0, 123, 80)], 7)
    add(tr, train_rows, "rot.jpg", 120, 80, [("Tomato leaf", 1, 1, 70, 110)], 8, declared=(80, 120), exif=6)
    add(te, test_rows, "t1.jpg", 120, 80, [("Tomato leaf", 1, 1, 50, 40)], 9)
    (te / "ok1.jpg").write_bytes((tr / "ok1.jpg").read_bytes())  # exact cross-split duplicate
    _xml(te / "ok1.xml", "ok1.jpg", 120, 80, [("Tomato leaf", 1, 1, 50, 40)])
    test_rows.append(["ok1.jpg", 120, 80, "Tomato leaf", 1, 1, 50, 40])
    # same bytes as TRAIN/ok1.jpg but a contradictory label (planted label noise)
    (te / "mislabeled.jpg").write_bytes((tr / "ok1.jpg").read_bytes())
    _xml(te / "mislabeled.xml", "mislabeled.jpg", 120, 80, [("Potato leaf", 1, 1, 50, 40)])
    test_rows.append(["mislabeled.jpg", 120, 80, "Potato leaf", 1, 1, 50, 40])

    for name, rows in (("train_labels.csv", train_rows), ("test_labels.csv", test_rows)):
        with (raw / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows(rows)

    man = tmp_path / "manifests"
    man.mkdir()
    entries = list(mrm.iter_entries(raw))
    mrm.write_files_csv(entries, man / "syn.raw-files.csv")
    (man / "syn.raw-manifest.json").write_text(json.dumps({
        "raw_dir": "synthetic", "git": {"commit": "synthetic"}, "tree_sha256": mrm.tree_digest(entries)}))
    return raw, man


def _run(raw: Path, man: Path, out: Path) -> int:
    return ad.main(["--raw-dir", str(raw), "--manifest-dir", str(man), "--name", "syn", "--out-dir", str(out),
                    "--per-class", "1", "--overwrite-previews"])


def test_audit_detects_planted_defects(synthetic_raw: tuple[Path, Path], tmp_path: Path) -> None:
    raw, man = synthetic_raw
    out = tmp_path / "audit"
    assert _run(raw, man, out) == 0
    stats = json.loads((out / "stats.json").read_text())
    codes = stats["issues_by_code"]

    rs = stats["files"]["TRAIN"]["reconciliation_status"]
    assert rs["csv_xml_conflict"] == 1 and rs["unannotated"] == 1 and rs["xml_only"] == 1
    assert rs["consistent"] == 5  # ok1, ok2, scaled, oob, rot
    assert stats["files"]["TRAIN"]["orphans"]["csv_filenames_without_image"] == ["web.jpg"]
    assert codes["xml_filename_field_mismatch"]["total"] == 1
    assert codes["annotation_size_mismatch"]["by_split"] == {"TRAIN": 2}  # scaled.jpg: csv + xml
    assert codes["out_of_bounds"]["total"] >= 2  # oob.jpg and scaled.jpg boxes
    assert codes["annotation_in_exif_rotated_frame"]["total"] == 1
    assert codes["exact_duplicate_image_cross_split"]["by_split"] == {"TRAIN": 1, "TEST": 2}
    d = stats["duplicates"]
    assert d["exact_duplicate_groups_cross_split"] == 1
    assert d["candidate_pairs_with_different_labels_cross_split"] == 1  # TRAIN/ok1 vs TEST/mislabeled
    assert d["candidate_pairs_with_different_labels_within_split"] == 1  # TEST/ok1 vs TEST/mislabeled
    assert len(d["candidate_pairs_d0_with_different_labels"]) == 2
    assert stats["meta"]["files_verified_against_manifest"] == 23  # 2 csv + 11 imgs + 10 xml

    tr = stats["splits"]["TRAIN"]
    assert tr["classes"]["Tomato leaf"]["images"] == 5
    assert tr["classes"]["Apple leaf"] == {"images": 1, "boxes": 1, "images_single_class": 0}
    assert tr["mixed_tomato_and_non_tomato_images"] == 1

    for f in ("report.md", "issues.csv", "images.csv", "near-duplicates.csv", "previews/index.csv"):
        assert (out / f).is_file(), f
    assert list((out / "previews").glob("sample_*.jpg"))
    assert "Data Audit Report" in (out / "report.md").read_text()

    # Re-run is deterministic for everything except timestamps/runtime.
    first = json.loads((out / "stats.json").read_text())
    assert _run(raw, man, out) == 0
    second = json.loads((out / "stats.json").read_text())
    for s in (first, second):
        s["meta"].pop("generated_at_utc")
        s["meta"].pop("elapsed_s")
    assert first == second


def test_audit_aborts_when_raw_differs_from_manifest(synthetic_raw: tuple[Path, Path], tmp_path: Path) -> None:
    raw, man = synthetic_raw
    _img(raw / "TRAIN" / "ok1.jpg", 120, 80, seed=99)  # tamper
    assert _run(raw, man, tmp_path / "audit") == 1


def test_previews_dir_not_overwritten_without_flag(synthetic_raw: tuple[Path, Path], tmp_path: Path) -> None:
    raw, man = synthetic_raw
    out = tmp_path / "audit"
    (out / "previews").mkdir(parents=True)
    (out / "previews" / "keep.jpg").write_bytes(b"synthetic")
    rc = ad.main(["--raw-dir", str(raw), "--manifest-dir", str(man), "--name", "syn", "--out-dir", str(out)])
    assert rc == 1 and (out / "previews" / "keep.jpg").exists()


def test_size_mismatch_issue_classification() -> None:
    assert ad.size_mismatch_issue((0.0, 0.0), (10.0, 10.0), None)[0] == "annotation_size_missing"
    assert ad.size_mismatch_issue((None, None), (10.0, 10.0), None)[0] == "annotation_size_missing"
    code, detail = ad.size_mismatch_issue((200.0, 100.0), (100.0, 50.0), None)
    assert code == "annotation_size_mismatch" and "scale_x=0.5000" in detail and "aspect_delta=0.0000" in detail
