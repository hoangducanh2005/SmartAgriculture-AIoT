#!/usr/bin/env python3
"""P1.3 data audit for the PlantDoc Object Detection raw snapshot.

Read-only: nothing under the raw directory is modified. Every file read is
checked against the P1.2 manifest (sha256) so the audit is tied to an exact
snapshot; any mismatch aborts.

What is checked (docs/CV-PIPELINE.md §3.2):
  1. CSV schema; VOC XML structure (DTD/entities refused).
  2. Reconciliation image file <-> CSV rows <-> XML file; orphans.
  3. Full image decode, real format vs extension, mode, EXIF orientation,
     declared (CSV/XML) size vs real size.
  4. Box validity (finite, positive size, in image), duplicate boxes.
  5. Per split x class statistics, mixed-class images, box size distribution
     (on images whose CSV and XML agree = "consistent" set).
  6. Exact duplicates (sha256) and near-duplicate candidates (pHash), within
     and across TRAIN/TEST.
  7. Stratified random previews (seed) + issue / small-box / near-dup sheets.

Usage:
    python -I cv/scripts/audit_dataset.py --raw-dir datasets/raw/plantdoc \
        --manifest-dir datasets/manifests --name plantdoc \
        --out-dir experiments/data-audit --seed 42 --overwrite-previews

Exit codes: 0 = audit completed (findings may exist), 1 = raw snapshot does
not match manifest / fatal input error.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# python -I drops the script directory from sys.path; re-add only our own (trusted) directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

import image_checks as ic  # noqa: E402
import plantdoc_annotations as pa  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("TRAIN", "TEST")
HIST_MAX_DISTANCE = 12

# blocker = image/annotation cannot be used in P1.5 without an explicit review decision.
SEVERITY: dict[str, str] = {
    "image_decode_failed": "blocker",
    "image_decode_warning": "warning",
    "extension_format_mismatch": "info",
    "multi_frame_image": "info",
    "non_rgb_mode": "info",
    "exif_orientation_present": "warning",
    "annotation_in_exif_rotated_frame": "warning",
    "annotation_size_mismatch": "blocker",
    "annotation_size_missing": "warning",
    "csv_inconsistent_dims": "blocker",
    "non_file_entry": "warning",
    "csv_xml_conflict": "blocker",
    "csv_only": "warning",
    "xml_only": "warning",
    "xml_empty": "info",
    "unannotated": "info",
    "xml_error": "blocker",
    "xml_filename_field_mismatch": "warning",
    "csv_orphan_filename": "warning",
    "xml_orphan": "warning",
    "csv_row_error": "blocker",
    "xml_object_error": "blocker",
    "ambiguous_xml_stem": "blocker",
    "empty_label": "blocker",
    "label_surrounding_whitespace": "info",
    "non_finite_coord": "blocker",
    "non_positive_width": "blocker",
    "non_positive_height": "blocker",
    "outside_image": "blocker",
    "out_of_bounds": "warning",
    "exact_duplicate_box": "warning",
    "same_coords_different_label": "blocker",
    "near_duplicate_box_same_label": "info",
    "high_iou_different_label": "warning",
    "exact_duplicate_image_within_split": "warning",
    "exact_duplicate_image_cross_split": "blocker",
    "filename_in_both_splits": "warning",
    "near_duplicate_candidate_within_split": "info",
    "near_duplicate_candidate_cross_split": "warning",
}
RECONCILIATION_CODES = {"csv_xml_conflict", "csv_only", "xml_only", "xml_empty", "unannotated", "xml_error"}


@dataclass
class Issue:
    split: str
    image: str
    source: str
    code: str
    detail: str = ""

    @property
    def severity(self) -> str:
        return SEVERITY[self.code]


@dataclass
class SplitData:
    split: str
    csv_header: list[str] = field(default_factory=list)
    csv_rows: list[pa.CsvRow] = field(default_factory=list)
    csv_by_fn: dict[str, list[pa.CsvRow]] = field(default_factory=dict)
    xml_by_stem: dict[str, pa.VocAnnotation] = field(default_factory=dict)
    images: dict[str, ic.ImageInfo] = field(default_factory=dict)
    statuses: dict[str, pa.ImageStatus] = field(default_factory=dict)
    orphans: dict[str, list[str]] = field(default_factory=dict)
    ref_dims: dict[str, tuple[float, float]] = field(default_factory=dict)
    ref_frame: dict[str, str] = field(default_factory=dict)  # "stored" | "exif_transposed"
    resolved: dict[str, list[pa.Box]] = field(default_factory=dict)  # consistent set only


# ---------------------------------------------------------------------------
# Loading + per-file checks
# ---------------------------------------------------------------------------


class ManifestMismatch(RuntimeError):
    pass


def load_manifest(manifest_dir: Path, name: str) -> tuple[dict, dict[str, str]]:
    manifest = json.loads((manifest_dir / f"{name}.raw-manifest.json").read_text(encoding="utf-8"))
    with (manifest_dir / f"{name}.raw-files.csv").open(encoding="utf-8", newline="") as fh:
        hashes = {row["path"]: row["sha256"] for row in csv.DictReader(fh)}
    return manifest, hashes


def _check_hash(rel: str, sha: str, hashes: dict[str, str], verified: Counter) -> None:
    expected = hashes.get(rel)
    if expected is None:
        raise ManifestMismatch(f"{rel}: not in raw manifest")
    if expected != sha:
        raise ManifestMismatch(f"{rel}: sha256 differs from raw manifest (raw data changed?)")
    verified["files"] += 1


def load_split(raw: Path, split: str, hashes: dict[str, str], issues: list[Issue], verified: Counter) -> SplitData:
    import hashlib

    sd = SplitData(split=split)
    csv_path = raw / f"{split.lower()}_labels.csv"
    _check_hash(csv_path.name, hashlib.sha256(csv_path.read_bytes()).hexdigest(), hashes, verified)
    sd.csv_header, sd.csv_rows = pa.read_label_csv(csv_path)
    by_fn: dict[str, list[pa.CsvRow]] = defaultdict(list)
    for r in sd.csv_rows:
        by_fn[r.filename].append(r)
        if r.error or r.box is None:
            issues.append(Issue(split, r.filename, "csv", "csv_row_error", f"line {r.line_no}: {r.error}"))
    sd.csv_by_fn = dict(by_fn)

    image_names: list[str] = []
    with os.scandir(raw / split) as it:
        entries = sorted(it, key=lambda e: e.name)
    for de in entries:
        if de.is_symlink() or not de.is_file(follow_symlinks=False):
            issues.append(Issue(split, de.name, "file", "non_file_entry", "symlink or directory; skipped"))
            continue
        path = Path(de.path)
        data = path.read_bytes()
        if de.name.endswith(".xml"):
            _check_hash(f"{split}/{de.name}", hashlib.sha256(data).hexdigest(), hashes, verified)
            voc = pa.parse_voc_xml(data, de.name)
            sd.xml_by_stem[de.name[: -len(".xml")]] = voc
            if voc.error:
                issues.append(Issue(split, de.name, "xml", "xml_error", voc.error))
            for err in voc.object_errors:
                issues.append(Issue(split, de.name, "xml", "xml_object_error", err))
        else:
            info = ic.inspect_image(path, data)
            _check_hash(f"{split}/{de.name}", info.sha256, hashes, verified)
            sd.images[de.name] = info
            image_names.append(de.name)
            _image_issues(split, info, issues)

    sd.statuses, sd.orphans = pa.reconcile_split(image_names, sd.xml_by_stem, sd.csv_by_fn)
    for fn in sd.orphans["csv_filenames_without_image"]:
        claimed_by = sorted(s + ".xml" for s, v in sd.xml_by_stem.items() if v.filename_field == fn)
        issues.append(Issue(split, fn, "csv", "csv_orphan_filename",
                            f"{len(sd.csv_by_fn[fn])} CSV row(s); XML files whose <filename> is this name: {claimed_by}"))
    for stem in sd.orphans["xml_without_image"]:
        v = sd.xml_by_stem[stem]
        issues.append(Issue(split, stem + ".xml", "xml", "xml_orphan",
                            f"<filename>={v.filename_field!r}, {len(v.boxes)} box(es), size={v.width}x{v.height}"))
    return sd


def _image_issues(split: str, info: ic.ImageInfo, issues: list[Issue]) -> None:
    if not info.ok:
        issues.append(Issue(split, info.name, "image", "image_decode_failed", info.error or ""))
        return
    for w in info.warnings:
        issues.append(Issue(split, info.name, "image", "image_decode_warning", w))
    if ic.extension_matches_format(info.name, info.format) is False:
        issues.append(Issue(split, info.name, "image", "extension_format_mismatch",
                            f"ext={ic.normalized_extension(info.name)!r} decoded={info.format}"))
    if info.n_frames > 1:
        issues.append(Issue(split, info.name, "image", "multi_frame_image", f"n_frames={info.n_frames}"))
    if info.mode != "RGB":
        issues.append(Issue(split, info.name, "image", "non_rgb_mode", f"mode={info.mode}"))
    if info.exif_orientation not in (None, 1):
        issues.append(Issue(split, info.name, "image", "exif_orientation_present",
                            f"orientation={info.exif_orientation}"))


# ---------------------------------------------------------------------------
# Annotation checks
# ---------------------------------------------------------------------------


def declared_dims(sd: SplitData, name: str) -> list[tuple[str, tuple[float | None, float | None]]]:
    out: list[tuple[str, tuple[float | None, float | None]]] = []
    for r in sd.csv_by_fn.get(name, []):
        out.append(("csv", (r.width, r.height)))
    st = sd.statuses[name]
    if st.xml_stem is not None:
        v = sd.xml_by_stem[st.xml_stem]
        out.append(("xml", (v.width, v.height)))
    return out


def size_mismatch_issue(declared: tuple[float | None, float | None], actual: tuple[float, float],
                        exif: int | None) -> tuple[str, str]:
    """Classify a declared-vs-actual size difference: missing (0/None) or mismatch with scale factors."""
    dw, dh = declared
    if not dw or not dh:
        return "annotation_size_missing", f"declared={declared} actual={actual} exif={exif}"
    sx, sy = actual[0] / dw, actual[1] / dh
    return ("annotation_size_mismatch",
            f"declared={declared} actual={actual} exif={exif} scale_x={sx:.4f} scale_y={sy:.4f} "
            f"aspect_delta={abs(sx / sy - 1):.4f}")


def check_annotations(sd: SplitData, issues: list[Issue], dup_iou: float) -> None:
    split = sd.split
    for name, st in sd.statuses.items():
        info = sd.images[name]
        if st.status in RECONCILIATION_CODES:
            issues.append(Issue(split, name, "reconcile", st.status,
                                f"csv_rows={st.csv_rows} xml_boxes={st.xml_boxes} {' '.join(st.notes)}".strip()))
        for note in st.notes:
            if note.startswith("xml_filename_field="):
                issues.append(Issue(split, name, "xml", "xml_filename_field_mismatch", note))
            elif note == "ambiguous_xml_stem":
                issues.append(Issue(split, name, "xml", "ambiguous_xml_stem", ""))
        rows = sd.csv_by_fn.get(name, [])
        if rows and not pa.csv_dims_consistent(rows):
            issues.append(Issue(split, name, "csv", "csv_inconsistent_dims",
                                str(sorted({(r.width, r.height) for r in rows}, key=str))))
        if not info.ok:
            continue

        stored = (float(info.width), float(info.height))  # type: ignore[arg-type]
        ref, frame = stored, "stored"
        decl = declared_dims(sd, name)
        if decl:
            mismatched = [(src, d) for src, d in decl if d != stored]
            if mismatched:
                transposed = (stored[1], stored[0])
                if info.exif_orientation in ic.EXIF_TRANSPOSING and all(d == transposed for _, d in decl):
                    ref, frame = transposed, "exif_transposed"
                    issues.append(Issue(split, name, "image", "annotation_in_exif_rotated_frame",
                                        f"declared={decl[0][1]} stored={stored} orientation={info.exif_orientation}"))
                else:
                    for src, d in sorted(set(mismatched), key=str):
                        issues.append(Issue(split, name, src, *size_mismatch_issue(d, stored, info.exif_orientation)))
        sd.ref_dims[name], sd.ref_frame[name] = ref, frame

        sources: list[tuple[str, list[pa.Box]]] = []
        csv_boxes = [r.box for r in rows if r.box is not None]
        xml_boxes = sd.xml_by_stem[st.xml_stem].boxes if st.xml_stem is not None else []
        if st.status == "consistent":
            sources.append(("csv+xml", csv_boxes))
            sd.resolved[name] = csv_boxes
        else:
            if csv_boxes:
                sources.append(("csv", csv_boxes))
            if xml_boxes:
                sources.append(("xml", xml_boxes))
        for src, boxes in sources:
            for b in boxes:
                for code, detail in pa.validate_box(b, ref[0], ref[1]):
                    issues.append(Issue(split, name, src, code, f"{b.label!r}: {detail}"))
            for code, i, j, detail in pa.find_duplicate_boxes(boxes, dup_iou):
                issues.append(Issue(split, name, src, code, f"boxes #{i},#{j}: {detail}"))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _q(values: list[float], qs=(0, 5, 25, 50, 75, 95, 100)) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{q:02d}": round(float(np.percentile(arr, q)), 5) for q in qs}


def is_tomato(label: str) -> bool:
    return label.strip().lower().startswith("tomato")


def box_metrics(b: pa.Box, w: float, h: float, imgsz: int = 640) -> dict[str, float]:
    bw, bh = max(b.width, 0.0), max(b.height, 0.0)
    return {
        "rel_area": (bw * bh) / (w * h) if w > 0 and h > 0 else float("nan"),
        "min_side_at_imgsz": min(bw, bh) * imgsz / max(w, h) if max(w, h) > 0 else float("nan"),
        "aspect": bw / bh if bh > 0 else float("inf"),
    }


def bucket_min_side(v: float) -> str:
    return "<8" if v < 8 else "8-16" if v < 16 else "16-32" if v < 32 else ">=32"


def bucket_rel_area(v: float) -> str:
    return "<1%" if v < 0.01 else "1-10%" if v < 0.10 else "10-50%" if v < 0.50 else ">=50%"


def split_statistics(sd: SplitData) -> dict:
    per_class: dict[str, dict] = defaultdict(lambda: {"images": 0, "boxes": 0, "images_single_class": 0})
    combos: Counter[str] = Counter()
    mixed = mixed_tomato_other = 0
    rel_areas: dict[str, list[float]] = defaultdict(list)
    min_sides: dict[str, list[float]] = defaultdict(list)
    min_side_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    area_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    boxes_per_image: list[int] = []
    for name, boxes in sd.resolved.items():
        labels = sorted({b.label for b in boxes})
        boxes_per_image.append(len(boxes))
        for lab in labels:
            per_class[lab]["images"] += 1
            if len(labels) == 1:
                per_class[lab]["images_single_class"] += 1
        if len(labels) > 1:
            mixed += 1
            combos[" + ".join(labels)] += 1
            if any(is_tomato(x) for x in labels) and not all(is_tomato(x) for x in labels):
                mixed_tomato_other += 1
        w, h = sd.ref_dims[name]
        for b in boxes:
            per_class[b.label]["boxes"] += 1
            m = box_metrics(b, w, h)
            for key in (b.label, "__all__"):
                rel_areas[key].append(m["rel_area"])
                min_sides[key].append(m["min_side_at_imgsz"])
                min_side_buckets[key][bucket_min_side(m["min_side_at_imgsz"])] += 1
                area_buckets[key][bucket_rel_area(m["rel_area"])] += 1

    pending: dict[str, int] = Counter()
    for name, st in sd.statuses.items():
        if st.status != "consistent":
            src = sd.csv_by_fn.get(name, [])
            labels = [r.box.label for r in src if r.box] or (
                [b.label for b in sd.xml_by_stem[st.xml_stem].boxes] if st.xml_stem else [])
            for lab in labels:
                pending[lab] += 1

    infos = [i for i in sd.images.values() if i.ok]
    return {
        "classes": {k: dict(v) for k, v in sorted(per_class.items())},
        "boxes_in_non_consistent_images_by_label": dict(sorted(pending.items())),
        "consistent_images": len(sd.resolved),
        "consistent_boxes": sum(len(b) for b in sd.resolved.values()),
        "boxes_per_image": _q(boxes_per_image),
        "mixed_class_images": mixed,
        "mixed_tomato_and_non_tomato_images": mixed_tomato_other,
        "top_label_combinations": dict(combos.most_common(20)),
        "box_rel_area_quantiles": {k: _q(v) for k, v in sorted(rel_areas.items())},
        "box_min_side_at_640_quantiles": {k: _q(v) for k, v in sorted(min_sides.items())},
        "box_min_side_at_640_buckets": {k: dict(v) for k, v in sorted(min_side_buckets.items())},
        "box_rel_area_buckets": {k: dict(v) for k, v in sorted(area_buckets.items())},
        "image_width_quantiles": _q([i.width for i in infos]),
        "image_height_quantiles": _q([i.height for i in infos]),
        "images_max_side_below_640": sum(1 for i in infos if max(i.width, i.height) < 640),
    }


def file_statistics(sd: SplitData) -> dict:
    infos = list(sd.images.values())
    return {
        "image_files": len(infos),
        "xml_files": len(sd.xml_by_stem),
        "decoded_ok": sum(i.ok for i in infos),
        "decode_failed": sum(not i.ok for i in infos),
        "formats": dict(Counter(str(i.format) for i in infos)),
        "modes": dict(Counter(str(i.mode) for i in infos)),
        "extensions_normalized": dict(Counter(ic.normalized_extension(i.name) for i in infos)),
        "exif_orientation": dict(Counter(str(i.exif_orientation) for i in infos)),
        "csv_header": sd.csv_header,
        "csv_rows": len(sd.csv_rows),
        "csv_unique_filenames": len(sd.csv_by_fn),
        "csv_raw_label_counts": dict(sorted(Counter(r.box.label for r in sd.csv_rows if r.box).items())),
        "xml_boxes_total": sum(len(v.boxes) for v in sd.xml_by_stem.values()),
        "xml_difficult_boxes": sum(v.difficult for v in sd.xml_by_stem.values()),
        "xml_truncated_boxes": sum(v.truncated for v in sd.xml_by_stem.values()),
        "reconciliation_status": dict(sorted(Counter(s.status for s in sd.statuses.values()).items())),
        "orphans": sd.orphans,
        "annotation_frame": dict(Counter(sd.ref_frame.values())),
        "exif_orientation_by_annotation_frame": {
            f"{o}|{f}": n for (o, f), n in sorted(Counter(
                (str(sd.images[k].exif_orientation), v) for k, v in sd.ref_frame.items()).items())
        },
    }


# ---------------------------------------------------------------------------
# Duplicates (cross-split leakage)
# ---------------------------------------------------------------------------


def duplicate_analysis(data: dict[str, SplitData], issues: list[Issue], threshold: int) -> tuple[dict, list[dict]]:
    by_sha: dict[str, list[tuple[str, str]]] = defaultdict(list)
    items: list[tuple[str, str, ic.ImageInfo]] = []
    for split, sd in data.items():
        for name, info in sd.images.items():
            by_sha[info.sha256].append((split, name))
            if info.ok:
                items.append((split, name, info))
    exact_within = exact_cross = 0
    for members in by_sha.values():
        if len(members) < 2:
            continue
        splits = {s for s, _ in members}
        code = "exact_duplicate_image_cross_split" if len(splits) > 1 else "exact_duplicate_image_within_split"
        if len(splits) > 1:
            exact_cross += 1
        else:
            exact_within += 1
        for s, n in members:
            others = [f"{s2}/{n2}" for s2, n2 in members if (s2, n2) != (s, n)]
            issues.append(Issue(s, n, "image", code, f"same sha256 as {others}"))

    names = {split: set(sd.images) for split, sd in data.items()}
    both = sorted(set.intersection(*names.values())) if len(names) > 1 else []
    for n in both:
        for s in data:
            issues.append(Issue(s, n, "file", "filename_in_both_splits", ""))

    hashes = [info.phash for _, _, info in items]
    hist = ic.distance_histogram(hashes, HIST_MAX_DISTANCE)  # type: ignore[arg-type]
    pairs = ic.near_duplicate_pairs(hashes, threshold)  # type: ignore[arg-type]
    rows: list[dict] = []
    cross_pairs = within_pairs = 0
    for i, j, d in sorted(pairs, key=lambda t: (t[2], t[0], t[1])):
        sa, na, ia = items[i]
        sb, nb, ib = items[j]
        cross = sa != sb
        cross_pairs += cross
        within_pairs += not cross
        labels_a = sorted({b.label for b in data[sa].resolved.get(na, [])})
        labels_b = sorted({b.label for b in data[sb].resolved.get(nb, [])})
        rows.append({
            "split_a": sa, "image_a": na, "split_b": sb, "image_b": nb,
            "phash_distance": d, "dhash_distance": ic.hamming(ia.dhash, ib.dhash),  # type: ignore[arg-type]
            "cross_split": cross, "same_sha256": ia.sha256 == ib.sha256,
            "labels_a": "|".join(labels_a), "labels_b": "|".join(labels_b),
            "labels_equal": labels_a == labels_b,
        })
        code = "near_duplicate_candidate_cross_split" if cross else "near_duplicate_candidate_within_split"
        issues.append(Issue(sa, na, "image", code, f"pHash d={d} vs {sb}/{nb}"))
        issues.append(Issue(sb, nb, "image", code, f"pHash d={d} vs {sa}/{na}"))

    # connected components of candidate pairs (groups for leakage-safe splitting in P1.5)
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = defaultdict(list)
    for k in range(len(items)):
        groups[find(k)].append(k)
    multi = [g for g in groups.values() if len(g) > 1]

    summary = {
        "exact_duplicate_groups_within_split": exact_within,
        "exact_duplicate_groups_cross_split": exact_cross,
        "filenames_in_both_splits": both,
        "phash_threshold": threshold,
        "phash_pair_distance_histogram_0_to_12": hist,
        "near_duplicate_candidate_pairs": len(pairs),
        "near_duplicate_candidate_pairs_cross_split": cross_pairs,
        "near_duplicate_candidate_pairs_within_split": within_pairs,
        "candidate_pairs_with_different_labels_cross_split": sum(
            1 for r in rows if r["cross_split"] and not r["labels_equal"]),
        "candidate_pairs_with_different_labels_within_split": sum(
            1 for r in rows if not r["cross_split"] and not r["labels_equal"]),
        "candidate_pairs_d0_with_different_labels": [
            f"{r['split_a']}/{r['image_a']} [{r['labels_a']}] <-> {r['split_b']}/{r['image_b']} [{r['labels_b']}]"
            for r in rows if r["phash_distance"] == 0 and not r["labels_equal"]],
        "near_duplicate_candidate_groups": len(multi),
        "images_in_candidate_groups": sum(len(g) for g in multi),
        "largest_candidate_group": max((len(g) for g in multi), default=0),
    }
    return summary, rows


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def render_tile(path: Path, boxes: list[pa.Box], caption: str, color_of: dict[str, tuple[int, int, int]],
                exif_transposed: bool, tile: int = 300) -> Image.Image:
    cap_h = 34
    canvas = Image.new("RGB", (tile, tile + cap_h), (32, 32, 32))
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    try:
        with Image.open(path) as im:
            im.load()
            if exif_transposed:
                im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
    except Exception as exc:
        draw.text((6, 6), f"DECODE FAILED\n{type(exc).__name__}", fill=(255, 80, 80), font=font)
        draw.text((4, tile + 2), caption[:90], fill=(255, 255, 255), font=font)
        return canvas
    w, h = im.size
    s = min(tile / w, tile / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    ox, oy = (tile - nw) // 2, (tile - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (ox, oy))
    for b in boxes:
        c = color_of.get(b.label, (255, 255, 255))
        x0, y0, x1, y1 = ox + b.xmin * s, oy + b.ymin * s, ox + b.xmax * s, oy + b.ymax * s
        draw.rectangle([x0, y0, x1, y1], outline=c, width=2)
        tag = b.label[:22]
        tw = draw.textlength(tag, font=font)
        draw.rectangle([x0, y0, x0 + tw + 4, y0 + 13], fill=c)
        draw.text((x0 + 2, y0 + 1), tag, fill=(0, 0, 0), font=font)
    lines = [caption[:52], caption[52:104]]
    draw.text((4, tile + 2), lines[0], fill=(255, 255, 255), font=font)
    draw.text((4, tile + 17), lines[1], fill=(200, 200, 200), font=font)
    return canvas


def save_sheets(tiles: list[Image.Image], out_dir: Path, prefix: str, cols: int = 4, rows: int = 3) -> list[str]:
    names: list[str] = []
    per = cols * rows
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        tw, th = chunk[0].size
        sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
        for idx, t in enumerate(chunk):
            sheet.paste(t, ((idx % cols) * tw, (idx // cols) * th))
        name = f"{prefix}_{k // per + 1:02d}.jpg"
        sheet.save(out_dir / name, quality=85)
        names.append(name)
    return names


def make_previews(raw: Path, data: dict[str, SplitData], issues: list[Issue], near_rows: list[dict],
                  out_dir: Path, seed: int, per_class: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = sorted({b.label for sd in data.values() for bs in sd.resolved.values() for b in bs})
    color_of = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(labels)}
    rng = random.Random(seed)
    index: list[dict] = []

    def tile_for(split: str, name: str, reason: str) -> Image.Image:
        sd = data[split]
        st = sd.statuses.get(name)
        boxes = sd.resolved.get(name)
        src = "csv+xml"
        if boxes is None and st is not None:
            if st.xml_stem is not None and sd.xml_by_stem[st.xml_stem].boxes:
                boxes, src = sd.xml_by_stem[st.xml_stem].boxes, "xml"
            else:
                boxes, src = [r.box for r in sd.csv_by_fn.get(name, []) if r.box], "csv"
        boxes = boxes or []
        caption = f"{split}/{name} | {len(boxes)} box ({src}) | {reason}"
        return render_tile(raw / split / name, boxes, caption, color_of,
                           sd.ref_frame.get(name) == "exif_transposed")

    # 1. stratified random sample: up to `per_class` images per (split, label)
    sample: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for split, sd in data.items():
        by_label: dict[str, list[str]] = defaultdict(list)
        for name, boxes in sorted(sd.resolved.items()):
            for lab in sorted({b.label for b in boxes}):
                by_label[lab].append(name)
        for lab in sorted(by_label):
            for name in rng.sample(by_label[lab], min(per_class, len(by_label[lab]))):
                if (split, name) not in seen:
                    seen.add((split, name))
                    sample.append((split, name, f"sample:{lab}"))
    sheets_sample = save_sheets([tile_for(s, n, r) for s, n, r in sample], out_dir, "sample")
    index += [{"sheet_prefix": "sample", "split": s, "image": n, "reason": r} for s, n, r in sample]

    # 2. images with blocker/warning issues (one tile per image), excluding near-dup candidates
    flagged: dict[tuple[str, str], list[str]] = defaultdict(list)
    for it in issues:
        if it.severity in ("blocker", "warning") and not it.code.startswith("near_duplicate") \
                and it.image in data[it.split].images:
            flagged[(it.split, it.image)].append(it.code)
    issue_list = [(s, n, ",".join(sorted(set(c)))) for (s, n), c in sorted(flagged.items())]
    sheets_issue = save_sheets([tile_for(s, n, r) for s, n, r in issue_list], out_dir, "issues") if issue_list else []
    index += [{"sheet_prefix": "issues", "split": s, "image": n, "reason": r} for s, n, r in issue_list]

    # 3. images holding the smallest boxes (min side at 640)
    smallest: list[tuple[float, str, str]] = []
    for split, sd in data.items():
        for name, boxes in sd.resolved.items():
            w, h = sd.ref_dims[name]
            smallest.append((min(box_metrics(b, w, h)["min_side_at_imgsz"] for b in boxes), split, name))
    small = [(s, n, f"min_side@640={v:.1f}px") for v, s, n in sorted(smallest)[:12]]
    sheets_small = save_sheets([tile_for(s, n, r) for s, n, r in small], out_dir, "smallbox")
    index += [{"sheet_prefix": "smallbox", "split": s, "image": n, "reason": r} for s, n, r in small]

    # 4. near-duplicate candidate pairs, cross-split first (pairs side by side)
    ordered = sorted(near_rows, key=lambda r: (not r["cross_split"], r["phash_distance"]))[:48]
    pair_tiles: list[Image.Image] = []
    for r in ordered:
        reason = f"pHash d={r['phash_distance']} dHash d={r['dhash_distance']}"
        pair_tiles.append(tile_for(r["split_a"], r["image_a"], reason))
        pair_tiles.append(tile_for(r["split_b"], r["image_b"], reason))
        index.append({"sheet_prefix": "neardup", "split": r["split_a"], "image": r["image_a"],
                      "reason": f"{reason} vs {r['split_b']}/{r['image_b']}"})
    sheets_near = save_sheets(pair_tiles, out_dir, "neardup", cols=4, rows=3) if pair_tiles else []

    with (out_dir / "index.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sheet_prefix", "split", "image", "reason"])
        w.writeheader()
        w.writerows(index)
    return {
        "seed": seed,
        "per_class_per_split": per_class,
        "sample_images": len(sample),
        "issue_images": len(issue_list),
        "smallbox_images": len(small),
        "neardup_pairs_rendered": len(ordered),
        "sheets": {"sample": sheets_sample, "issues": sheets_issue, "smallbox": sheets_small, "neardup": sheets_near},
        "frame": "stored pixels (EXIF not applied) unless annotation is in EXIF-rotated frame",
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_images_csv(data: dict[str, SplitData], path: Path) -> None:
    cols = ["split", "image", "status", "sha256", "size_bytes", "decoded", "format", "ext_matches_format", "mode",
            "width", "height", "exif_orientation", "annotation_frame", "csv_rows", "xml_boxes",
            "consistent_boxes", "labels", "phash", "dhash", "notes"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for split, sd in data.items():
            for name in sorted(sd.images):
                i, st = sd.images[name], sd.statuses[name]
                boxes = sd.resolved.get(name, [])
                w.writerow([split, name, st.status, i.sha256, i.size_bytes, i.ok, i.format,
                            ic.extension_matches_format(name, i.format), i.mode, i.width, i.height,
                            i.exif_orientation, sd.ref_frame.get(name, ""), st.csv_rows, st.xml_boxes,
                            len(boxes), "|".join(sorted({b.label for b in boxes})),
                            f"{i.phash:016x}" if i.phash is not None else "",
                            f"{i.dhash:016x}" if i.dhash is not None else "", ";".join(st.notes)])


def write_issues_csv(issues: list[Issue], path: Path) -> None:
    order = {"blocker": 0, "warning": 1, "info": 2}
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["severity", "code", "split", "image", "source", "detail"])
        for it in sorted(issues, key=lambda x: (order[x.severity], x.code, x.split, x.image, x.detail)):
            w.writerow([it.severity, it.code, it.split, it.image, it.source, it.detail])


def write_rows_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _git_head() -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                           check=False, timeout=30)
        return p.stdout.strip() if p.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render_report(stats: dict) -> str:
    m = stats["meta"]
    L: list[str] = [
        "# Data Audit Report — PlantDoc Object Detection (P1.3)",
        "",
        "> Auto-generated by `cv/scripts/audit_dataset.py`. All numbers are computed from the raw snapshot below; "
        "no value is typed by hand. Interpretation and class-map proposal belong to P1.4.",
        "",
        f"- Generated (UTC): {m['generated_at_utc']} | runtime {m['elapsed_s']} s | seed {m['seed']}",
        f"- Raw snapshot: `{m['raw_dir']}` @ `{m['raw_commit']}`; tree_sha256 `{m['raw_tree_sha256']}`",
        f"- Files verified against manifest sha256: {m['files_verified_against_manifest']}",
        f"- Statistics use the **consistent set**: images whose CSV rows and XML objects are identical. "
        f"Other images are listed in `issues.csv`.",
        f"- Severity: blocker = cannot be used in P1.5 without a review decision; warning = needs a policy; "
        f"info = recorded only.",
        "",
        "## 1. Files, decoding and schema",
        "",
    ]
    rows = []
    for s, f in stats["files"].items():
        rows.append([s, f["image_files"], f["xml_files"], f["csv_rows"], f["csv_unique_filenames"], f["decoded_ok"],
                     f["decode_failed"], f["formats"], f["modes"], f["exif_orientation"]])
    L += _md_table(["Split", "Image files", "XML", "CSV rows", "CSV filenames", "Decoded", "Failed", "Formats",
                    "Modes", "EXIF orientation"], rows)
    L += ["", f"CSV header: `{next(iter(stats['files'].values()))['csv_header']}`", ""]
    L += ["## 2. Reconciliation image ↔ CSV ↔ XML", ""]
    statuses = sorted({k for f in stats["files"].values() for k in f["reconciliation_status"]})
    L += _md_table(["Split", *statuses, "CSV names w/o image", "XML w/o image"],
                   [[s, *[f["reconciliation_status"].get(k, 0) for k in statuses],
                     len(f["orphans"]["csv_filenames_without_image"]), len(f["orphans"]["xml_without_image"])]
                    for s, f in stats["files"].items()])
    L += ["", "## 3. Issues by code", ""]
    L += _md_table(["Severity", "Code", *stats["files"].keys(), "Total"],
                   [[v["severity"], k, *[v["by_split"].get(s, 0) for s in stats["files"]], v["total"]]
                    for k, v in stats["issues_by_code"].items()])
    L += ["", "## 4. Classes (consistent set)", ""]
    labels = sorted({lab for s in stats["splits"].values() for lab in s["classes"]})
    crow = []
    for lab in labels:
        r = [("**" + lab + "**") if is_tomato(lab) else lab]
        for s in stats["splits"].values():
            c = s["classes"].get(lab, {"images": 0, "boxes": 0, "images_single_class": 0})
            r += [c["images"], c["boxes"], c["images_single_class"]]
        crow.append(r)
    hdr = ["Raw label"]
    for s in stats["splits"]:
        hdr += [f"{s} imgs", f"{s} boxes", f"{s} single-class imgs"]
    L += _md_table(hdr, crow)
    L += ["", "Tomato labels are in bold (name starts with 'Tomato'). Images can contain several labels, so image "
          "counts per label do not sum to the number of images.", ""]
    for s, sp in stats["splits"].items():
        L += [f"- {s}: consistent images {sp['consistent_images']}, boxes {sp['consistent_boxes']}, "
              f"mixed-class images {sp['mixed_class_images']} (tomato + non-tomato: "
              f"{sp['mixed_tomato_and_non_tomato_images']}), boxes/image {sp['boxes_per_image']}"]
    L += ["", "### Mixed-class images: label combinations", ""]
    for s, sp in stats["splits"].items():
        L += [f"- {s}: {sp['top_label_combinations'] or 'none'}"]
    L += ["", "### Tomato labels only (consistent set, before any de-duplication)", ""]
    trow = []
    for lab in labels:
        if not is_tomato(lab):
            continue
        tr = stats["splits"].get("TRAIN", {}).get("classes", {}).get(lab, {"images": 0, "boxes": 0})
        te = stats["splits"].get("TEST", {}).get("classes", {}).get(lab, {"images": 0, "boxes": 0})
        trow.append([lab, tr["images"], tr["boxes"], te["images"], te["boxes"],
                     "yes" if te["images"] < 20 else "no"])
    L += _md_table(["Raw label", "TRAIN imgs", "TRAIN boxes", "TEST imgs", "TEST boxes",
                    "TEST imgs < 20 (CV-PIPELINE §3.3 hint)"], trow)
    L += ["", "### Boxes in non-consistent images (excluded above, by raw label)", ""]
    for s, sp in stats["splits"].items():
        L += [f"- {s}: {sp['boxes_in_non_consistent_images_by_label'] or 'none'}"]
    L += ["", "### EXIF orientation × annotation frame (decoded images)", ""]
    for s, f in stats["files"].items():
        L += [f"- {s}: {f['exif_orientation_by_annotation_frame']} (orientation|frame; 'stored' = declared size "
              f"equals stored pixel size, 'exif_transposed' = declared size equals EXIF-rotated size)"]
    L += ["", "## 5. Box size (consistent set)", ""]
    for s, sp in stats["splits"].items():
        L += [f"- {s} all boxes: min side after resizing longest image side to 640 px buckets "
              f"{sp['box_min_side_at_640_buckets'].get('__all__')}; relative area buckets "
              f"{sp['box_rel_area_buckets'].get('__all__')}; images with max side < 640: "
              f"{sp['images_max_side_below_640']}"]
    L += ["", "Per-label quantiles are in `stats.json` (`box_rel_area_quantiles`, `box_min_side_at_640_quantiles`).",
          "", "## 6. Duplicates and leakage", ""]
    d = stats["duplicates"]
    L += [f"- Exact duplicate groups (sha256): within split {d['exact_duplicate_groups_within_split']}, "
          f"cross split {d['exact_duplicate_groups_cross_split']}",
          f"- Filenames present in both splits: {len(d['filenames_in_both_splits'])}",
          f"- pHash pair-distance histogram d=0..12 (all decoded images, both splits): "
          f"{d['phash_pair_distance_histogram_0_to_12']}",
          f"- Near-duplicate **candidates** at pHash ≤ {d['phash_threshold']}: {d['near_duplicate_candidate_pairs']} "
          f"pairs ({d['near_duplicate_candidate_pairs_cross_split']} cross-split, "
          f"{d['near_duplicate_candidate_pairs_within_split']} within split), "
          f"{d['near_duplicate_candidate_groups']} groups covering {d['images_in_candidate_groups']} images "
          f"(largest {d['largest_candidate_group']}). Candidates need visual review (`previews/neardup_*.jpg`, "
          f"`near-duplicates.csv`).",
          f"- Candidate pairs whose label sets differ (consistent set; empty set = image not in consistent set): "
          f"cross-split {d['candidate_pairs_with_different_labels_cross_split']}, within split "
          f"{d['candidate_pairs_with_different_labels_within_split']}.",
          "- pHash d=0 pairs with different labels (possible label noise / contradictory labels):", ""]
    L += [f"  - {x}" for x in d["candidate_pairs_d0_with_different_labels"]] or ["  - none"]
    L += [""]
    p = stats["previews"]
    L += ["## 7. Previews", "",
          f"- Stratified random sample: up to {p['per_class_per_split']} image(s) per (split, label), seed "
          f"{p['seed']} → {p['sample_images']} images; issue images {p['issue_images']}; smallest-box images "
          f"{p['smallbox_images']}; near-dup pairs rendered {p['neardup_pairs_rendered']}.",
          f"- Sheets: {p['sheets']}", f"- Drawing frame: {p['frame']}. Index: `previews/index.csv`.", "",
          "## 8. Output files", "",
          "- `stats.json` — all aggregates above; `issues.csv` — one row per finding; `images.csv` — per-image "
          "metadata (sha256, size, status, labels, pHash); `near-duplicates.csv` — candidate pairs; `previews/` — "
          "contact sheets (derived from dataset images, not committed).", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--manifest-dir", type=Path, required=True)
    ap.add_argument("--name", default="plantdoc")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-class", type=int, default=2, help="preview images per (split, label)")
    ap.add_argument("--phash-threshold", type=int, default=6, help="near-duplicate candidate max Hamming distance")
    ap.add_argument("--dup-box-iou", type=float, default=0.9)
    ap.add_argument("--overwrite-previews", action="store_true",
                    help="delete existing *.jpg / index.csv in <out-dir>/previews before writing")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    manifest, hashes = load_manifest(args.manifest_dir, args.name)
    preview_dir = args.out_dir / "previews"
    if preview_dir.exists() and any(preview_dir.iterdir()):
        if not args.overwrite_previews:
            print(f"ERROR: {preview_dir} is not empty; pass --overwrite-previews", file=sys.stderr)
            return 1
        for p in preview_dir.iterdir():
            if p.is_file() and (p.suffix == ".jpg" or p.name == "index.csv"):
                p.unlink()

    issues: list[Issue] = []
    verified: Counter = Counter()
    data: dict[str, SplitData] = {}
    try:
        for split in SPLITS:
            data[split] = load_split(args.raw_dir, split, hashes, issues, verified)
    except ManifestMismatch as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1
    for sd in data.values():
        check_annotations(sd, issues, args.dup_box_iou)
    dup_summary, near_rows = duplicate_analysis(data, issues, args.phash_threshold)
    preview_summary = make_previews(args.raw_dir, data, issues, near_rows, preview_dir, args.seed, args.per_class)

    by_code: dict[str, dict] = {}
    for it in issues:
        e = by_code.setdefault(it.code, {"severity": it.severity, "total": 0, "by_split": Counter()})
        e["total"] += 1
        e["by_split"][it.split] += 1
    order = {"blocker": 0, "warning": 1, "info": 2}
    issues_by_code = {k: {"severity": v["severity"], "total": v["total"], "by_split": dict(v["by_split"])}
                      for k, v in sorted(by_code.items(), key=lambda kv: (order[kv[1]["severity"]], kv[0]))}

    import PIL

    stats = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_by": "cv/scripts/audit_dataset.py",
            "repo_git_head": _git_head(),
            "raw_dir": manifest.get("raw_dir"),
            "raw_commit": manifest["git"]["commit"],
            "raw_tree_sha256": manifest["tree_sha256"],
            "files_verified_against_manifest": verified["files"],
            "seed": args.seed,
            "params": {"per_class": args.per_class, "phash_threshold": args.phash_threshold,
                       "dup_box_iou": args.dup_box_iou, "imgsz_for_box_size": 640},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pillow": PIL.__version__},
            "elapsed_s": None,
        },
        "files": {s: file_statistics(sd) for s, sd in data.items()},
        "splits": {s: split_statistics(sd) for s, sd in data.items()},
        "issues_by_code": issues_by_code,
        "issue_severity_totals": dict(Counter(it.severity for it in issues)),
        "duplicates": dup_summary,
        "previews": preview_summary,
    }
    stats["meta"]["elapsed_s"] = round(time.monotonic() - t0, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_issues_csv(issues, args.out_dir / "issues.csv")
    write_images_csv(data, args.out_dir / "images.csv")
    write_rows_csv(near_rows, args.out_dir / "near-duplicates.csv",
                   ["split_a", "image_a", "split_b", "image_b", "phash_distance", "dhash_distance", "cross_split",
                    "same_sha256", "labels_a", "labels_b", "labels_equal"])
    (args.out_dir / "report.md").write_text(render_report(stats), encoding="utf-8")

    print(f"verified {verified['files']} files against manifest; elapsed {stats['meta']['elapsed_s']} s")
    print(f"issues by severity: {stats['issue_severity_totals']}")
    for k, v in issues_by_code.items():
        print(f"  [{v['severity']}] {k}: {v['by_split']}")
    print(f"wrote {args.out_dir}/{{report.md,stats.json,issues.csv,images.csv,near-duplicates.csv,previews/}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
