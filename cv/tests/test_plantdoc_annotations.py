"""Unit tests for cv/scripts/plantdoc_annotations.py (SYNTHETIC fixtures only)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import plantdoc_annotations as pa

HEADER = "filename,width,height,class,xmin,ymin,xmax,ymax\n"


def voc(filename: str, w: int, h: int, objects: list[tuple[str, int, int, int, int]], difficult: int = 0) -> bytes:
    objs = "".join(
        f"<object><name>{n}</name><difficult>{difficult}</difficult><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for n, a, b, c, d in objects
    )
    return (f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height>"
            f"<depth>3</depth></size>{objs}</annotation>").encode()


# --- CSV -------------------------------------------------------------------


def test_read_label_csv_parses_rows_and_flags_errors(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text(HEADER + "a.jpg,100,50,Tomato leaf,1,2,30,40\n"
                 "b.jpg,100,50,Tomato leaf,x,2,30,40\n"
                 "c.jpg,100,50\n", encoding="utf-8")
    header, rows = pa.read_label_csv(p)
    assert header == list(pa.EXPECTED_CSV_COLUMNS)
    assert rows[0].box == pa.Box("Tomato leaf", 1, 2, 30, 40) and rows[0].error is None
    assert rows[0].width == 100 and rows[0].height == 50
    assert rows[1].box is None and "xmin" in (rows[1].error or "")
    assert rows[2].error and rows[2].error.startswith("field_count")


def test_read_label_csv_missing_column_raises(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("filename,class,xmin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        pa.read_label_csv(p)


def test_read_label_csv_keeps_quoted_commas_in_filename(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text(HEADER + '"x, y.jpg",10,10,L,1,1,5,5\n', encoding="utf-8")
    _, rows = pa.read_label_csv(p)
    assert rows[0].filename == "x, y.jpg"


# --- VOC XML ---------------------------------------------------------------


def test_parse_voc_xml_basic() -> None:
    ann = pa.parse_voc_xml(voc("a.jpg", 100, 50, [("L", 1, 2, 3, 4), ("M", 5, 6, 7, 8)], difficult=1), "a.xml")
    assert ann.error is None and ann.filename_field == "a.jpg"
    assert (ann.width, ann.height, ann.depth) == (100, 50, 3)
    assert ann.boxes == [pa.Box("L", 1, 2, 3, 4), pa.Box("M", 5, 6, 7, 8)]
    assert ann.difficult == 2


def test_parse_voc_xml_refuses_dtd_and_entities() -> None:
    data = b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "y">]><annotation>&x;</annotation>'
    assert pa.parse_voc_xml(data, "evil.xml").error == "unsafe_xml_dtd_or_entity"


def test_parse_voc_xml_malformed_and_object_errors() -> None:
    assert (pa.parse_voc_xml(b"<annotation><size>", "bad.xml").error or "").startswith("xml_parse_error")
    data = b"<annotation><object><name>L</name></object><object><name>L</name><bndbox><xmin>a</xmin>" \
           b"<ymin>1</ymin><xmax>2</xmax><ymax>3</ymax></bndbox></object></annotation>"
    ann = pa.parse_voc_xml(data, "x.xml")
    assert ann.error is None and ann.boxes == [] and len(ann.object_errors) == 2


def test_image_stem() -> None:
    assert pa.image_stem("a.b.jpg") == "a.b"
    assert pa.image_stem("x.jpg?w=300&h=200") == "x"
    assert pa.image_stem("noext") == "noext"


# --- Box validation --------------------------------------------------------


@pytest.mark.parametrize(
    ("box", "codes"),
    [
        (pa.Box("L", 0, 0, 100, 50), []),
        (pa.Box("L", 10, 0, 5, 20), ["non_positive_width"]),
        (pa.Box("L", 0, 10, 5, 10), ["non_positive_height"]),
        (pa.Box("L", -2, 0, 50, 51), ["out_of_bounds"]),
        (pa.Box("L", 150, 0, 200, 20), ["outside_image"]),
        (pa.Box("L", math.nan, 0, 5, 5), ["non_finite_coord"]),
        (pa.Box(" L", 0, 0, 5, 5), ["label_surrounding_whitespace"]),
        (pa.Box("  ", 0, 0, 5, 5), ["empty_label"]),
    ],
)
def test_validate_box(box: pa.Box, codes: list[str]) -> None:
    assert [c for c, _ in pa.validate_box(box, 100, 50)] == codes


def test_validate_box_reports_overflow_amount() -> None:
    [(code, detail)] = pa.validate_box(pa.Box("L", 0, 0, 104, 50), 100, 50)
    assert code == "out_of_bounds" and "overflow_px=4" in detail


def test_validate_box_without_image_size_skips_bounds() -> None:
    assert pa.validate_box(pa.Box("L", -5, -5, 1e6, 1e6), None, None) == []


def test_iou() -> None:
    a = pa.Box("L", 0, 0, 10, 10)
    assert pa.iou(a, a) == 1.0
    assert pa.iou(a, pa.Box("L", 20, 20, 30, 30)) == 0.0
    assert pa.iou(a, pa.Box("L", 5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_find_duplicate_boxes() -> None:
    boxes = [pa.Box("A", 0, 0, 10, 10), pa.Box("A", 0, 0, 10, 10), pa.Box("B", 0, 0, 10, 10),
             pa.Box("A", 0, 0, 10, 10.5)]
    codes = {(c, i, j) for c, i, j, _ in pa.find_duplicate_boxes(boxes, 0.9)}
    assert ("exact_duplicate_box", 0, 1) in codes
    assert ("same_coords_different_label", 0, 2) in codes
    assert ("near_duplicate_box_same_label", 0, 3) in codes
    assert ("high_iou_different_label", 2, 3) in codes


# --- Reconciliation --------------------------------------------------------


def _rows(fn: str, boxes: list[tuple[str, int, int, int, int]], w: int = 100, h: int = 50) -> list[pa.CsvRow]:
    return [pa.CsvRow(i + 2, fn, w, h, pa.Box(*b)) for i, b in enumerate(boxes)]


def test_reconcile_split_statuses_and_orphans() -> None:
    b1 = ("L", 1, 2, 3, 4)
    b2 = ("M", 5, 6, 7, 8)
    images = ["ok.jpg", "conflict.jpg", "csvonly.jpg", "xmlonly.jpg", "empty.jpg", "none.jpg", "renamed.jpg?w=1"]
    xml = {
        "ok": pa.parse_voc_xml(voc("ok.jpg", 100, 50, [b1]), "ok.xml"),
        "conflict": pa.parse_voc_xml(voc("conflict.jpg", 100, 50, [b1]), "conflict.xml"),
        "xmlonly": pa.parse_voc_xml(voc("xmlonly.jpg", 100, 50, [b1]), "xmlonly.xml"),
        "empty": pa.parse_voc_xml(voc("empty.jpg", 100, 50, []), "empty.xml"),
        "renamed": pa.parse_voc_xml(voc("renamed.jpg", 100, 50, [b1]), "renamed.xml"),
        "ghost": pa.parse_voc_xml(voc("ghost.jpg", 100, 50, [b1]), "ghost.xml"),
    }
    csv_by_fn = {
        "ok.jpg": _rows("ok.jpg", [b1]),
        "conflict.jpg": _rows("conflict.jpg", [b1, b2]),
        "csvonly.jpg": _rows("csvonly.jpg", [b1]),
        "renamed.jpg": _rows("renamed.jpg", [b1]),
    }
    st, orphans = pa.reconcile_split(images, xml, csv_by_fn)
    assert {k: v.status for k, v in st.items()} == {
        "ok.jpg": "consistent", "conflict.jpg": "csv_xml_conflict", "csvonly.jpg": "csv_only",
        "xmlonly.jpg": "xml_only", "empty.jpg": "xml_empty", "none.jpg": "unannotated",
        "renamed.jpg?w=1": "xml_only",
    }
    assert "xml_filename_field='renamed.jpg'" in st["renamed.jpg?w=1"].notes
    assert orphans == {"csv_filenames_without_image": ["renamed.jpg"], "xml_without_image": ["ghost"]}


def test_reconcile_box_order_does_not_matter_but_duplicates_do() -> None:
    b1, b2 = ("L", 1, 2, 3, 4), ("M", 5, 6, 7, 8)
    xml = {"a": pa.parse_voc_xml(voc("a.jpg", 100, 50, [b2, b1]), "a.xml"),
           "b": pa.parse_voc_xml(voc("b.jpg", 100, 50, [b1]), "b.xml")}
    st, _ = pa.reconcile_split(["a.jpg", "b.jpg"], xml,
                               {"a.jpg": _rows("a.jpg", [b1, b2]), "b.jpg": _rows("b.jpg", [b1, b1])})
    assert st["a.jpg"].status == "consistent"
    assert st["b.jpg"].status == "csv_xml_conflict"


def test_reconcile_ambiguous_stem() -> None:
    xml = {"a": pa.parse_voc_xml(voc("a.jpg", 1, 1, []), "a.xml")}
    st, _ = pa.reconcile_split(["a.jpg", "a.png"], xml, {})
    assert "ambiguous_xml_stem" in st["a.jpg"].notes and "ambiguous_xml_stem" in st["a.png"].notes


def test_csv_dims_consistent() -> None:
    assert pa.csv_dims_consistent(_rows("a", [("L", 1, 1, 2, 2)] * 2))
    assert not pa.csv_dims_consistent(_rows("a", [("L", 1, 1, 2, 2)]) + _rows("a", [("L", 1, 1, 2, 2)], w=7))
