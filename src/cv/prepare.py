"""P1: audit AGM-HS, group duplicates, split train/val/test and write a fixed manifest.

Deterministic for a given raw file + config:
 1. verify the raw parquet sha256; read columns image, crop_type, label (``mask`` is never read);
 2. fully decode every image; sha256 of file bytes and of RGB pixels; 64-bit pHash/dHash;
 3. stop on labels outside ``classes`` or missing crop_type (nothing is dropped silently);
 4. exclude, with a recorded reason: undecodable images, extra copies of pixel-identical
    images (first copy kept), and pixel-identical copies whose labels disagree (all removed);
 5. group images that share a source key parsed from the image filename (tray position,
    ``split.source_group_regex``) and union pHash near-duplicates (<= split.phash_max_distance);
 6. stratified group split on (label, crop_type), seeded: a group never spans two splits;
 7. export the kept images' original bytes unchanged, write the manifest, validate it, and
    write reports/cv/data-audit.md, data-stats.json, excluded.csv, near-duplicates.csv
    (+ previews/, gitignored because it contains dataset pixels).

Usage:
    python -m src.cv.prepare --config configs/cv.yaml [--clean] [--no-previews]

Exit codes: 0 = all validation checks pass, 1 = a check failed, 2 = input rejected.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw

from src.cv.config import DEFAULT_CONFIG, REPO_ROOT, load_config, repo_path
from src.cv.download import sha256_file
from src.cv.image_checks import ImageInfo, distance_histogram, hamming, inspect_image, near_duplicate_pairs

MANIFEST_COLUMNS = ["image_id", "path", "crop_type", "label", "class_id", "group_id", "split", "source_index", "sha256"]
SPLITS = ("train", "val", "test")
READ_COLUMNS = ["image", "crop_type", "label"]
FORMAT_EXT = {"PNG": "png", "JPEG": "jpg", "BMP": "bmp", "WEBP": "webp", "TIFF": "tif", "GIF": "gif"}
HIST_MAX = 12


class InputError(ValueError):
    """The raw data cannot be prepared without a human decision (unknown labels, bad schema...)."""


@dataclass
class Sample:
    source_index: int
    image_id: str
    crop_type: str
    label: str
    src_name: str | None
    info: ImageInfo
    pixel_sha256: str | None = None
    source_key: str | None = None
    exclude_reason: str | None = None
    group_id: str | None = None
    split: str | None = None

    @property
    def kept(self) -> bool:
        return self.exclude_reason is None


# ----------------------------------------------------------------------------- reading / audit


def read_raw(parquet: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows with only ``READ_COLUMNS`` plus the full list of column names in the file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = pq.read_schema(parquet).names
    missing = [c for c in READ_COLUMNS if c not in names]
    if missing:
        raise InputError(f"{parquet.name}: missing columns {missing}; found {names}")
    table = pq.read_table(parquet, columns=READ_COLUMNS)
    image_type = table.schema.field("image").type
    if not (pa.types.is_struct(image_type) and image_type.get_field_index("bytes") >= 0):
        raise InputError(f"column 'image' must be a struct with 'bytes', got {image_type}")
    return table.to_pylist(), names


def pixel_sha256(data: bytes) -> str:
    """Hash of decoded RGB pixels + size: equal for pixel-identical images in different encodings."""
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
    return hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def inspect_rows(rows: Sequence[dict[str, Any]], prefix: str) -> list[Sample]:
    samples = []
    for i, row in enumerate(rows):
        image = row.get("image") or {}
        data, name = image.get("bytes"), image.get("path")
        if data is None:
            info = ImageInfo(name=name or str(i), sha256="", size_bytes=0, ok=False, error="missing image bytes")
        else:
            info = inspect_image(Path(name or str(i)), data=data)
        s = Sample(i, f"{prefix}_{i:05d}", row.get("crop_type"), row.get("label"), name, info)
        if info.ok:
            s.pixel_sha256 = pixel_sha256(data)
        samples.append(s)
    return samples


def check_fields(samples: Iterable[Sample], classes: Sequence[str]) -> None:
    """Refuse unknown labels or missing crop_type instead of silently dropping them."""
    bad_labels = Counter(s.label for s in samples if s.label not in classes)
    no_crop = sum(1 for s in samples if not isinstance(s.crop_type, str) or not s.crop_type)
    problems = []
    if bad_labels:
        problems.append(f"labels outside {list(classes)}: {dict(bad_labels)}")
    if no_crop:
        problems.append(f"{no_crop} rows without crop_type")
    if problems:
        raise InputError("; ".join(problems) + " — decide the mapping before preparing")


def assign_source_keys(samples: Sequence[Sample], pattern: str | None) -> None:
    """Set ``source_key`` from the original filename via the regex's ``key`` group.

    A filename that does not match stops the run: grouping must not silently skip images.
    """
    if not pattern:
        return
    regex = re.compile(pattern)
    unmatched = []
    for s in samples:
        m = regex.search(s.src_name or "")
        if m is None:
            unmatched.append(s.src_name)
        else:
            s.source_key = m.group("key")
    if unmatched:
        raise InputError(f"{len(unmatched)} image names do not match split.source_group_regex, "
                         f"e.g. {unmatched[:3]}")


def mark_exclusions(samples: Sequence[Sample]) -> dict[str, int]:
    """Exclude undecodable images and pixel-identical copies; return duplicate statistics."""
    for s in samples:
        if not s.info.ok:
            s.exclude_reason = "decode_error"
    by_hash: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.kept:
            by_hash[s.pixel_sha256].append(s)
    stats = Counter(exact_groups=0, exact_extra_copies=0, label_conflict_groups=0,
                    label_conflict_images=0, crop_mismatch_groups=0)
    for members in by_hash.values():
        if len(members) < 2:
            continue
        stats["exact_groups"] += 1
        if len({m.crop_type for m in members}) > 1:
            stats["crop_mismatch_groups"] += 1
        if len({m.label for m in members}) > 1:
            stats["label_conflict_groups"] += 1
            stats["label_conflict_images"] += len(members)
            for m in members:
                m.exclude_reason = "duplicate_label_conflict"
        else:
            stats["exact_extra_copies"] += len(members) - 1
            for m in members[1:]:
                m.exclude_reason = f"exact_duplicate_of:{members[0].image_id}"
    return dict(stats)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def assign_groups(kept: Sequence[Sample], max_distance: int) -> list[tuple[Sample, Sample, int]]:
    """Union same-source-key images and near-duplicates; group_id = 'g_' + first member's image_id."""
    pairs = near_duplicate_pairs([s.info.phash for s in kept], max_distance)
    uf = UnionFind(len(kept))
    first_of_key: dict[str, int] = {}
    for idx, s in enumerate(kept):
        if s.source_key is not None:
            uf.union(first_of_key.setdefault(s.source_key, idx), idx)
    for i, j, _ in pairs:
        uf.union(i, j)
    for idx, s in enumerate(kept):
        s.group_id = f"g_{kept[uf.find(idx)].image_id}"
    return [(kept[i], kept[j], d) for i, j, d in pairs]


# ----------------------------------------------------------------------------- split


def group_strata(kept: Sequence[Sample]) -> list[tuple[str, str, int]]:
    """(group_id, stratum, size); stratum = most common (label, crop_type) of the members."""
    members: dict[str, list[Sample]] = defaultdict(list)
    for s in kept:
        members[s.group_id].append(s)
    out = []
    for gid in sorted(members):
        counts = Counter((m.label, m.crop_type) for m in members[gid])
        label, crop = min(counts, key=lambda k: (-counts[k], k))
        out.append((gid, f"{label}|{crop}", len(members[gid])))
    return out


def stratified_group_split(groups: Sequence[tuple[str, str, int]], ratios: dict[str, float],
                           seed: int) -> dict[str, str]:
    """Assign whole groups to splits so each stratum approaches ``ratios``.

    Per stratum, groups are visited largest first (seeded random order among equal sizes)
    and each goes to the split furthest below its target count (ties: train, val, test).
    """
    rng = random.Random(seed)
    by_stratum: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for gid, stratum, size in groups:
        by_stratum[stratum].append((gid, size))
    assignment: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        items = sorted(by_stratum[stratum])
        rng.shuffle(items)
        items.sort(key=lambda t: -t[1])
        total = sum(size for _, size in items)
        target = {k: ratios[k] * total for k in SPLITS}
        current = dict.fromkeys(SPLITS, 0)
        for gid, size in items:
            split = max(SPLITS, key=lambda k: target[k] - current[k])
            assignment[gid] = split
            current[split] += size
    return assignment


# ----------------------------------------------------------------------------- outputs


def rel(path: Path) -> str:
    """Repo-relative POSIX path when inside the repo (manifests stay machine independent)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def export_images(kept: Sequence[Sample], rows: Sequence[dict[str, Any]], images_dir: Path,
                  clean: bool) -> dict[str, Path]:
    """Write each kept image's original bytes unchanged; returns image_id -> path."""
    if clean and images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for s in kept:
        path = images_dir / f"{s.image_id}.{FORMAT_EXT.get(s.info.format, 'img')}"
        data = rows[s.source_index]["image"]["bytes"]
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        paths[s.image_id] = path
    return paths


def manifest_rows(kept: Sequence[Sample], paths: dict[str, Path], classes: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {"image_id": s.image_id, "path": rel(paths[s.image_id]), "crop_type": s.crop_type, "label": s.label,
         "class_id": classes.index(s.label), "group_id": s.group_id, "split": s.split,
         "source_index": s.source_index, "sha256": s.info.sha256}
        for s in kept
    ]


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(rows: Sequence[dict[str, Any]], samples: Sequence[Sample], pairs: Sequence[tuple[Sample, Sample, int]],
             classes: Sequence[str], images_dir: Path) -> list[dict[str, Any]]:
    """Independent checks over the written manifest; each is {name, ok, detail}."""
    checks = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ids = [r["image_id"] for r in rows]
    add("image_id unique", len(ids) == len(set(ids)), f"{len(ids)} rows")
    bad_cls = [r["image_id"] for r in rows if r["label"] not in classes or classes.index(r["label"]) != int(r["class_id"])]
    add("label <-> class_id matches classes", not bad_cls, f"{len(bad_cls)} mismatches")
    present = {(r["split"], r["label"]) for r in rows}
    missing = [f"{sp}/{c}" for sp in SPLITS for c in classes if (sp, c) not in present]
    add("every class present in every split", not missing and all(r["split"] in SPLITS for r in rows),
        f"missing: {missing}" if missing else "")
    group_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        group_splits[r["group_id"]].add(r["split"])
    crossing = [g for g, sp in group_splits.items() if len(sp) > 1]
    add("each group_id in exactly one split", not crossing, f"{len(crossing)} crossing groups")
    split_of = {r["image_id"]: r["split"] for r in rows}
    pixel_splits: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        if s.kept:
            pixel_splits[s.pixel_sha256].add(split_of[s.image_id])
    add("no pixel-identical image in two splits", all(len(v) == 1 for v in pixel_splits.values()))
    key_splits: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        if s.kept and s.source_key is not None:
            key_splits[s.source_key].add(split_of[s.image_id])
    add("each source key in exactly one split", all(len(v) == 1 for v in key_splits.values()),
        f"{len(key_splits)} keys")
    cross_pairs = [p for p in pairs if split_of[p[0].image_id] != split_of[p[1].image_id]]
    add("no near-duplicate pair across splits", not cross_pairs, f"{len(cross_pairs)} pairs")
    n_excl = sum(1 for s in samples if not s.kept)
    add("kept + excluded == raw rows", len(rows) + n_excl == len(samples),
        f"{len(rows)} + {n_excl} vs {len(samples)}")
    bad_files = [r["image_id"] for r in rows
                 if not repo_path(r["path"]).is_file() or sha256_file(repo_path(r["path"])) != r["sha256"]]
    add("manifest files exist with matching sha256", not bad_files, f"{len(bad_files)} bad")
    listed = {repo_path(r["path"]).resolve() for r in rows}
    stale = [p.name for p in images_dir.iterdir() if p.resolve() not in listed] if images_dir.exists() else []
    add("no stale files in images dir", not stale, f"{len(stale)} stale (rerun with --clean)" if stale else "")
    return checks


def contact_sheet(tiles: Sequence[tuple[bytes, str]], cols: int = 8, tile: int = 120) -> Image.Image:
    rows_n = max(1, -(-len(tiles) // cols))
    sheet = Image.new("RGB", (cols * tile, rows_n * (tile + 14)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (data, caption) in enumerate(tiles):
        x, y = (k % cols) * tile, (k // cols) * (tile + 14)
        with Image.open(io.BytesIO(data)) as im:
            sheet.paste(im.convert("RGB").resize((tile, tile)), (x, y))
        draw.text((x + 2, y + tile), caption[:22], fill="black")
    return sheet


def write_previews(out_dir: Path, kept: Sequence[Sample], pairs: Sequence[tuple[Sample, Sample, int]],
                   rows: Sequence[dict[str, Any]], classes: Sequence[str], seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def data(s: Sample) -> bytes:
        return rows[s.source_index]["image"]["bytes"]

    for label in classes:
        pool = [s for s in kept if s.label == label]
        pick = sorted(rng.sample(pool, min(48, len(pool))), key=lambda s: (s.crop_type, s.source_index))
        contact_sheet([(data(s), s.crop_type) for s in pick]).save(out_dir / f"samples_{label}.jpg", quality=90)
    if pairs:
        sel = sorted(pairs, key=lambda p: (-p[2], p[0].source_index))[:24]  # most distant = most doubtful
        tiles = []
        for a, b, d in sel:
            tiles += [(data(a), f"d{d} {a.label[:4]} {a.image_id[-5:]}"), (data(b), f"d{d} {b.label[:4]} {b.image_id[-5:]}")]
        contact_sheet(tiles).save(out_dir / "near_duplicate_pairs.jpg", quality=90)


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str | None:
        p = subprocess.run(["git", "-C", str(REPO_ROOT), *cmd], capture_output=True, text=True, check=False)
        return p.stdout.strip() if p.returncode == 0 else None

    status = run("status", "--porcelain")
    return {"head": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def build_stats(cfg: dict[str, Any], column_names: list[str], samples: Sequence[Sample], dup: dict[str, int],
                pairs: Sequence[tuple[Sample, Sample, int]], hist: list[int], rows: Sequence[dict[str, Any]],
                checks: list[dict[str, Any]], manifest_path: Path) -> dict[str, Any]:
    classes, ds = cfg["classes"], cfg["dataset"]
    kept = [s for s in samples if s.kept]
    ok = [s for s in samples if s.info.ok]
    crop_by_label: dict[str, Counter] = defaultdict(Counter)
    for s in samples:
        crop_by_label[s.crop_type][s.label] += 1
    group_sizes = Counter(s.group_id for s in kept)
    group_labels: dict[str, set[str]] = defaultdict(set)
    for s in kept:
        group_labels[s.group_id].add(s.label)
    split_stats: dict[str, dict[str, int]] = {}
    for sp in SPLITS:
        members = [r for r in rows if r["split"] == sp]
        split_stats[sp] = {"total": len(members), **{c: sum(r["label"] == c for r in members) for c in classes},
                           "groups": len({r["group_id"] for r in members})}
    split_by_crop: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        split_by_crop[r["crop_type"]][r["split"]] += 1
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_state(),
        "config": {"seed": cfg["seed"], "classes": classes, "ratios": cfg["split"]["ratios"],
                   "phash_max_distance": cfg["split"]["phash_max_distance"],
                   "source_group_regex": cfg["split"].get("source_group_regex"), "hf_repo": ds["hf_repo"],
                   "revision": ds["revision"], "parquet_sha256": ds["parquet_sha256"]},
        "raw": {"rows": len(samples), "columns_in_file": column_names, "columns_read": READ_COLUMNS,
                "expected": ds.get("expected", {})},
        "decode": {"ok": len(ok), "failed": len(samples) - len(ok),
                   "formats": dict(Counter(s.info.format for s in ok)),
                   "modes": dict(Counter(s.info.mode for s in ok)),
                   "sizes": dict(Counter(f"{s.info.width}x{s.info.height}" for s in ok)),
                   "with_decoder_warnings": sum(bool(s.info.warnings) for s in samples),
                   "with_exif_orientation": sum(s.info.exif_orientation not in (None, 1) for s in ok),
                   "source_path_null": sum(s.src_name is None for s in samples),
                   "source_path_unique": len({s.src_name for s in samples if s.src_name is not None}),
                   "source_path_examples": [s.src_name for s in samples[:5]]},
        "labels_raw": dict(Counter(s.label for s in samples)),
        "crop_types_raw": len(crop_by_label),
        "crop_by_label": {c: {k: crop_by_label[c][k] for k in classes} for c in sorted(crop_by_label)},
        "duplicates": dup,
        "near_duplicates": {"max_distance": cfg["split"]["phash_max_distance"], "pairs": len(pairs),
                            "pairs_label_conflict": sum(a.label != b.label for a, b, _ in pairs),
                            "pairs_crop_mismatch": sum(a.crop_type != b.crop_type for a, b, _ in pairs),
                            "phash_distance_histogram_kept": {str(d): n for d, n in enumerate(hist)},
                            "source_keys_kept": len({s.source_key for s in kept if s.source_key is not None}),
                            "groups_total": len(group_sizes),
                            "groups_mixed_label": sum(len(v) > 1 for v in group_labels.values()),
                            "groups_with_2plus": sum(n > 1 for n in group_sizes.values()),
                            "largest_group": max(group_sizes.values(), default=0)},
        "excluded": dict(Counter((s.exclude_reason or "").split(":")[0] for s in samples if not s.kept)),
        "kept": len(kept),
        "split": split_stats,
        "split_by_crop": {c: {sp: split_by_crop[c][sp] for sp in SPLITS} for c in sorted(split_by_crop)},
        "checks": checks,
        "manifest": {"path": rel(manifest_path), "rows": len(rows), "sha256": sha256_file(manifest_path)},
    }


def render_report(st: dict[str, Any]) -> str:
    classes = st["config"]["classes"]
    exp = st["raw"]["expected"]
    nd = st["near_duplicates"]
    status = "PASS" if all(c["ok"] for c in st["checks"]) else "FAIL"
    L = [
        "# AGM-HS data audit & split (P1)", "",
        "_Generated by `python -m src.cv.prepare`; do not edit by hand._", "",
        f"- Status: **{status}** · generated {st['generated_at_utc']} · git `{(st['git']['head'] or '?')[:10]}`"
        f"{' (dirty)' if st['git']['dirty'] else ''}",
        f"- Source: `{st['config']['hf_repo']}` @ `{st['config']['revision']}`, parquet sha256 "
        f"`{st['config']['parquet_sha256'][:16]}…`",
        f"- Seed {st['config']['seed']}, ratios {st['config']['ratios']}, near-duplicate pHash ≤ {nd['max_distance']} bits, "
        f"source key regex `{st['config']['source_group_regex']}`",
        f"- Columns in file: {', '.join(st['raw']['columns_in_file'])}; read: {', '.join(st['raw']['columns_read'])} "
        "(`mask` never read)", "",
        "## Raw data vs dataset card", "",
        "| | Actual | Card |", "|---|---|---|",
        f"| images | {st['raw']['rows']} | {exp.get('total', '?')} |",
        *[f"| {c} | {st['labels_raw'].get(c, 0)} | {exp.get(c, '?')} |" for c in classes],
        f"| crop types | {st['crop_types_raw']} | {exp.get('crop_types', '?')} |", "",
        "## Decoding", "",
        f"- Decoded OK: {st['decode']['ok']}, failed: {st['decode']['failed']}, "
        f"with decoder warnings: {st['decode']['with_decoder_warnings']}, "
        f"EXIF orientation ≠ 1: {st['decode']['with_exif_orientation']}",
        f"- Formats: {st['decode']['formats']}; modes: {st['decode']['modes']}; sizes: {st['decode']['sizes']}",
        f"- Image `path` field: {st['decode']['source_path_null']} null, {st['decode']['source_path_unique']} unique "
        f"values; first: {st['decode']['source_path_examples']}", "",
        "## Crop type × label (raw)", "",
        "| crop_type | " + " | ".join(classes) + " | total |", "|---|" + "---|" * (len(classes) + 1),
        *[f"| {c} | " + " | ".join(str(v[k]) for k in classes) + f" | {sum(v.values())} |"
          for c, v in st["crop_by_label"].items()], "",
        "## Duplicates and exclusions", "",
        f"- Pixel-identical groups: {st['duplicates']['exact_groups']} "
        f"(extra copies removed: {st['duplicates']['exact_extra_copies']}; groups with conflicting labels: "
        f"{st['duplicates']['label_conflict_groups']} → {st['duplicates']['label_conflict_images']} images removed; "
        f"groups with differing crop_type: {st['duplicates']['crop_mismatch_groups']})",
        f"- Excluded by reason: {st['excluded'] or 'none'} (per image: `excluded.csv`)",
        f"- Kept: **{st['kept']}**", "",
        "## Groups and near-duplicates (kept images)", "",
        "pHash Hamming distance histogram over all kept pairs (0–12 bits):", "",
        "| bits | " + " | ".join(nd["phash_distance_histogram_kept"]) + " |",
        "|---|" + "---|" * len(nd["phash_distance_histogram_kept"]),
        "| pairs | " + " | ".join(str(v) for v in nd["phash_distance_histogram_kept"].values()) + " |", "",
        f"- Pairs ≤ {nd['max_distance']} bits: {nd['pairs']} (label differs: {nd['pairs_label_conflict']}, "
        f"crop differs: {nd['pairs_crop_mismatch']}); listed in `near-duplicates.csv`",
        f"- Source keys: {nd['source_keys_kept']}; groups after adding near-duplicates: {nd['groups_total']} "
        f"({nd['groups_with_2plus']} with ≥ 2 images, largest {nd['largest_group']}, "
        f"{nd['groups_mixed_label']} contain both labels)", "",
        "## Split (manifest)", "",
        "| split | total | " + " | ".join(classes) + " | groups |", "|---|---|" + "---|" * (len(classes) + 1),
        *[f"| {sp} | {v['total']} | " + " | ".join(str(v[c]) for c in classes) + f" | {v['groups']} |"
          for sp, v in st["split"].items()], "",
        "| crop_type | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS),
        *[f"| {c} | " + " | ".join(str(v[sp]) for sp in SPLITS) + " |" for c, v in st["split_by_crop"].items()], "",
        f"Manifest: `{st['manifest']['path']}` ({st['manifest']['rows']} rows, sha256 `{st['manifest']['sha256'][:16]}…`)", "",
        "## Validation checks", "",
        "| check | result | detail |", "|---|---|---|",
        *[f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |" for c in st["checks"]], "",
        "## Leakage limits", "",
        "The dataset card documents no tray, plant or session id. Grouping uses the tray position parsed "
        "from the original filename (meaning of the tokens inferred, not documented), so all patches of one "
        "source photo and of the same position on other days stay in one split; pixel-identical copies are "
        "removed and pHash near-duplicates merged. Residual risk: if trays are moved between positions, the "
        "same plants could still appear in two splits. All images come from one vertical farm, so test "
        "scores do not transfer to the ESP32-CAM domain, which must be checked separately (P3).", "",
    ]
    return "\n".join(L)


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--clean", action="store_true", help="delete the exported images dir before writing")
    parser.add_argument("--no-previews", action="store_true", help="skip contact sheets in <reports_dir>/previews")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ds, classes, seed = cfg["dataset"], list(cfg["classes"]), int(cfg["seed"])
    parquet = repo_path(ds["raw_dir"]) / ds["parquet_file"]
    if not parquet.is_file():
        print(f"ERROR: {rel(parquet)} not found — run `python -m src.cv.download` first", file=sys.stderr)
        return 2
    if sha256_file(parquet) != ds["parquet_sha256"]:
        print(f"ERROR: {rel(parquet)} sha256 differs from config dataset.parquet_sha256", file=sys.stderr)
        return 2

    try:
        rows, column_names = read_raw(parquet)
        samples = inspect_rows(rows, prefix=ds["name"])
        check_fields(samples, classes)
        assign_source_keys(samples, cfg["split"].get("source_group_regex"))
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    dup = mark_exclusions(samples)
    kept = [s for s in samples if s.kept]
    max_d = int(cfg["split"]["phash_max_distance"])
    pairs = assign_groups(kept, max_d)
    hist = distance_histogram([s.info.phash for s in kept], HIST_MAX)
    split_of_group = stratified_group_split(group_strata(kept), cfg["split"]["ratios"], seed)
    for s in kept:
        s.split = split_of_group[s.group_id]

    images_dir = repo_path(ds["processed_dir"]) / "images"
    paths = export_images(kept, rows, images_dir, clean=args.clean)
    mrows = manifest_rows(kept, paths, classes)
    manifest_path = repo_path(ds["manifest"])
    write_csv(manifest_path, MANIFEST_COLUMNS, mrows)
    checks = validate(mrows, samples, pairs, classes, images_dir)

    reports = repo_path(cfg["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "excluded.csv", ["image_id", "source_index", "label", "crop_type", "reason"],
              ({"image_id": s.image_id, "source_index": s.source_index, "label": s.label,
                "crop_type": s.crop_type, "reason": s.exclude_reason} for s in samples if not s.kept))
    split_of = {r["image_id"]: r["split"] for r in mrows}
    write_csv(reports / "near-duplicates.csv",
              ["image_id_a", "image_id_b", "phash_distance", "dhash_distance", "label_a", "label_b",
               "crop_a", "crop_b", "split"],
              ({"image_id_a": a.image_id, "image_id_b": b.image_id, "phash_distance": d,
                "dhash_distance": hamming(a.info.dhash, b.info.dhash), "label_a": a.label, "label_b": b.label,
                "crop_a": a.crop_type, "crop_b": b.crop_type, "split": split_of[a.image_id]} for a, b, d in pairs))
    stats = build_stats(cfg, column_names, samples, dup, pairs, hist, mrows, checks, manifest_path)
    (reports / "data-stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (reports / "data-audit.md").write_text(render_report(stats), encoding="utf-8")
    if not args.no_previews:
        write_previews(reports / "previews", kept, pairs, rows, classes, seed)

    for c in checks:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']} {c['detail']}")
    print(f"kept {len(kept)}/{len(samples)}; split " +
          ", ".join(f"{sp}={v['total']}" for sp, v in stats["split"].items()) +
          f"; manifest {rel(manifest_path)}; report {rel(reports / 'data-audit.md')}")
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
