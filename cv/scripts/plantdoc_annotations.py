"""Pure helpers for PlantDoc-style annotations: label CSV + Pascal VOC XML.

No file in the raw dataset is modified. Parsing never "fixes" data: invalid
values are reported to the caller, who decides (and documents) the policy.

Coordinates are kept exactly as written (as float) so that CSV and XML can be
compared value-for-value; no clipping, rounding or convention change here.
"""

from __future__ import annotations

import csv
import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_CSV_COLUMNS: tuple[str, ...] = ("filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax")
_COORD_COLUMNS = ("xmin", "ymin", "xmax", "ymax")


@dataclass(frozen=True)
class Box:
    label: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def key(self) -> tuple[str, float, float, float, float]:
        return (self.label, self.xmin, self.ymin, self.xmax, self.ymax)

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


@dataclass
class CsvRow:
    line_no: int
    filename: str
    width: float | None
    height: float | None
    box: Box | None
    error: str | None = None


@dataclass
class VocAnnotation:
    xml_name: str
    filename_field: str | None = None
    width: float | None = None
    height: float | None = None
    depth: float | None = None
    boxes: list[Box] = field(default_factory=list)
    difficult: int = 0
    truncated: int = 0
    error: str | None = None
    object_errors: list[str] = field(default_factory=list)


@dataclass
class ImageStatus:
    """Reconciliation of one image file with its CSV rows and its XML file."""

    image: str
    status: str  # consistent | csv_xml_conflict | csv_only | xml_only | xml_empty | xml_error | unannotated
    xml_stem: str | None
    csv_rows: int
    xml_boxes: int
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_number(text: str | None) -> float | None:
    """Parse a numeric field; ``None`` if missing/non-numeric. NaN/inf are returned as-is."""
    if text is None:
        return None
    try:
        return float(text.strip())
    except ValueError:
        return None


def read_label_csv(path: Path) -> tuple[list[str], list[CsvRow]]:
    """Read a PlantDoc label CSV. Raises ValueError if required columns are absent."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        idx = {name: i for i, name in enumerate(header)}
        missing = [c for c in EXPECTED_CSV_COLUMNS if c not in idx]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}; actual header={header}")
        rows: list[CsvRow] = []
        for rec in reader:
            line_no = reader.line_num
            if len(rec) != len(header):
                fn = rec[idx["filename"]] if len(rec) > idx["filename"] else ""
                rows.append(CsvRow(line_no, fn, None, None, None, f"field_count {len(rec)} != {len(header)}"))
                continue
            nums = {c: parse_number(rec[idx[c]]) for c in ("width", "height", *_COORD_COLUMNS)}
            bad = [c for c, v in nums.items() if v is None]
            box = None
            if all(nums[c] is not None for c in _COORD_COLUMNS):
                box = Box(rec[idx["class"]], nums["xmin"], nums["ymin"], nums["xmax"], nums["ymax"])  # type: ignore[arg-type]
            rows.append(
                CsvRow(line_no, rec[idx["filename"]], nums["width"], nums["height"], box,
                       f"non_numeric {bad}" if bad else None)
            )
    return header, rows


def parse_voc_xml(data: bytes, xml_name: str) -> VocAnnotation:
    """Parse Pascal VOC XML bytes. DTD/entity declarations are refused (untrusted input)."""
    ann = VocAnnotation(xml_name=xml_name)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        ann.error = "unsafe_xml_dtd_or_entity"
        return ann
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        ann.error = f"xml_parse_error: {exc}"
        return ann
    ann.filename_field = root.findtext("filename")
    size = root.find("size")
    if size is not None:
        ann.width = parse_number(size.findtext("width"))
        ann.height = parse_number(size.findtext("height"))
        ann.depth = parse_number(size.findtext("depth"))
    for i, obj in enumerate(root.findall("object")):
        label = obj.findtext("name")
        bb = obj.find("bndbox")
        if label is None or bb is None:
            ann.object_errors.append(f"object[{i}] missing name or bndbox")
            continue
        coords = [parse_number(bb.findtext(k)) for k in _COORD_COLUMNS]
        if any(c is None for c in coords):
            ann.object_errors.append(f"object[{i}] non-numeric bndbox")
            continue
        ann.boxes.append(Box(label, *coords))  # type: ignore[arg-type]
        ann.difficult += (obj.findtext("difficult") or "0").strip() == "1"
        ann.truncated += (obj.findtext("truncated") or "0").strip() == "1"
    return ann


def image_stem(name: str) -> str:
    """Name without the last extension; used to pair ``X.<ext>`` with ``X.xml``."""
    return name.rsplit(".", 1)[0] if "." in name else name


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_box(box: Box, img_w: float | None, img_h: float | None) -> list[tuple[str, str]]:
    """Return ``(issue_code, detail)`` pairs for one box. Nothing is corrected."""
    issues: list[tuple[str, str]] = []
    if not box.label.strip():
        issues.append(("empty_label", repr(box.label)))
    elif box.label != box.label.strip():
        issues.append(("label_surrounding_whitespace", repr(box.label)))
    coords = (box.xmin, box.ymin, box.xmax, box.ymax)
    if not all(math.isfinite(c) for c in coords):
        issues.append(("non_finite_coord", str(coords)))
        return issues
    if box.width <= 0:
        issues.append(("non_positive_width", f"xmin={box.xmin} xmax={box.xmax}"))
    if box.height <= 0:
        issues.append(("non_positive_height", f"ymin={box.ymin} ymax={box.ymax}"))
    if img_w is not None and img_h is not None:
        if box.xmin >= img_w or box.ymin >= img_h or box.xmax <= 0 or box.ymax <= 0:
            issues.append(("outside_image", f"box={coords} image={img_w:g}x{img_h:g}"))
        else:
            overflow = max(0.0, -box.xmin, -box.ymin, box.xmax - img_w, box.ymax - img_h)
            if overflow > 0:
                issues.append(("out_of_bounds", f"overflow_px={overflow:g} box={coords} image={img_w:g}x{img_h:g}"))
    return issues


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin))
    iy = max(0.0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin))
    inter = ix * iy
    union = max(a.width, 0) * max(a.height, 0) + max(b.width, 0) * max(b.height, 0) - inter
    return inter / union if union > 0 else 0.0


def find_duplicate_boxes(boxes: list[Box], iou_threshold: float = 0.9) -> list[tuple[str, int, int, str]]:
    """Pairs of suspicious boxes in one image: exact dup, same coords/different label, near-dup."""
    out: list[tuple[str, int, int, str]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            same_coords = (a.xmin, a.ymin, a.xmax, a.ymax) == (b.xmin, b.ymin, b.xmax, b.ymax)
            if same_coords and a.label == b.label:
                out.append(("exact_duplicate_box", i, j, a.label))
            elif same_coords:
                out.append(("same_coords_different_label", i, j, f"{a.label!r} vs {b.label!r}"))
            else:
                v = iou(a, b)
                if v >= iou_threshold:
                    code = "near_duplicate_box_same_label" if a.label == b.label else "high_iou_different_label"
                    out.append((code, i, j, f"iou={v:.3f} {a.label!r} / {b.label!r}"))
    return out


# ---------------------------------------------------------------------------
# Reconciliation of image files, CSV rows and XML files (one split)
# ---------------------------------------------------------------------------


def _box_multiset(boxes: list[Box]) -> list[tuple]:
    return sorted(b.key() for b in boxes)


def reconcile_split(
    image_names: list[str],
    xml_by_stem: dict[str, VocAnnotation],
    csv_by_filename: dict[str, list[CsvRow]],
) -> tuple[dict[str, ImageStatus], dict[str, list[str]]]:
    """Classify every image by annotation availability/agreement; list orphan annotations."""
    names = sorted(image_names)
    stem_counts = Counter(image_stem(n) for n in names)
    statuses: dict[str, ImageStatus] = {}
    used_stems: set[str] = set()
    for name in names:
        stem = image_stem(name)
        voc = xml_by_stem.get(stem)
        rows = csv_by_filename.get(name, [])
        notes: list[str] = []
        if voc is not None:
            used_stems.add(stem)
            if stem_counts[stem] > 1:
                notes.append("ambiguous_xml_stem")
            if voc.filename_field is not None and voc.filename_field != name:
                notes.append(f"xml_filename_field={voc.filename_field!r}")
            if voc.object_errors:
                notes.append(f"xml_object_errors={len(voc.object_errors)}")
        row_errors = [r for r in rows if r.error or r.box is None]
        if row_errors:
            notes.append(f"csv_row_errors={len(row_errors)}")
        csv_boxes = [r.box for r in rows if r.box is not None]

        if voc is not None and voc.error:
            status = "xml_error"
        elif voc is None and not rows:
            status = "unannotated"
        elif voc is None:
            status = "csv_only"
        elif not rows:
            status = "xml_only" if voc.boxes else "xml_empty"
        elif _box_multiset(csv_boxes) == _box_multiset(voc.boxes) and not row_errors and not voc.object_errors:
            status = "consistent"
        else:
            status = "csv_xml_conflict"
        statuses[name] = ImageStatus(
            image=name,
            status=status,
            xml_stem=stem if voc is not None else None,
            csv_rows=len(rows),
            xml_boxes=len(voc.boxes) if voc is not None else 0,
            notes=notes,
        )
    orphans = {
        "csv_filenames_without_image": sorted(set(csv_by_filename) - set(names)),
        "xml_without_image": sorted(set(xml_by_stem) - used_stems),
    }
    return statuses, orphans


def csv_dims_consistent(rows: list[CsvRow]) -> bool:
    """All CSV rows of one image declare the same width/height."""
    return len({(r.width, r.height) for r in rows}) <= 1
