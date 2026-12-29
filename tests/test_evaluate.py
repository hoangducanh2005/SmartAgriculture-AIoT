"""Tests for P3: evaluation helpers, end-to-end evaluate + figures on SYNTHETIC data (CPU)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")  # training-machine tests; skipped on the Raspberry Pi
import yaml

from src.cv import evaluate, train
from tests.test_train import synthetic_setup

CLASSES = ["healthy", "stressed"]


def test_threshold_table_coverage_and_accuracy() -> None:
    probs = np.array([[0.95, 0.05], [0.55, 0.45], [0.30, 0.70], [0.52, 0.48]])
    y = [0, 1, 1, 0]  # 2nd is wrong at conf 0.55, others right
    t = {d["threshold"]: d for d in evaluate.threshold_table(y, probs, CLASSES, [0.5, 0.6, 0.96])}
    assert t[0.5]["coverage"] == 1.0 and t[0.5]["accuracy_kept"] == pytest.approx(0.75)
    assert t[0.6]["n_kept"] == 2 and t[0.6]["n_unknown"] == 2 and t[0.6]["accuracy_kept"] == 1.0
    assert t[0.96]["n_kept"] == 0 and t[0.96]["accuracy_kept"] == 0.0


def test_accuracy_by_crop_sorted_worst_first() -> None:
    rows = [{"crop_type": c} for c in ("a", "a", "b", "b", "b")]
    out = evaluate.accuracy_by(rows, [0, 1, 0, 0, 1], [0, 0, 0, 0, 1])
    assert out == [{"crop_type": "a", "n": 2, "errors": 1, "accuracy": 0.5},
                   {"crop_type": "b", "n": 3, "errors": 0, "accuracy": 1.0}]


def add_test_split(cfg_path: Path) -> None:
    """Turn the synthetic val images into a test split too (the setup's test row has no file)."""
    cfg = yaml.safe_load(cfg_path.read_text())
    manifest = Path(cfg["dataset"]["manifest"])
    rows = [r for r in csv.DictReader(open(manifest)) if r["split"] != "test"]
    rows += [{**r, "image_id": "t_" + r["image_id"], "split": "test"} for r in rows if r["split"] == "val"]
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_evaluate_end_to_end_writes_metrics_and_figures(tmp_path: Path) -> None:
    cfg_path = synthetic_setup(tmp_path, epochs=1)
    add_test_split(cfg_path)
    assert train.main(["--config", str(cfg_path)]) == 0
    assert evaluate.main(["--config", str(cfg_path), "--device", "cpu", "--latency-n", "3", "--num-workers", "0"]) == 0

    reports = tmp_path / "reports"
    m = json.loads((reports / "evaluation" / "metrics.json").read_text())
    assert m["test"]["n"] == 8 and m["val"]["n"] == 8 and m["classes"] == CLASSES
    assert len(m["val_threshold_table"]) == len(evaluate.THRESHOLDS)
    assert m["latency"][0]["n"] == 3 and m["latency"][0]["device"] == "cpu"
    assert sum(d["n"] for d in m["test_by_crop"]) == 8
    preds = list(csv.DictReader(open(reports / "evaluation" / "predictions_test.csv")))
    assert len(preds) == 8 and set(preds[0]) >= {"image_id", "label", "pred", "confidence"}
    figs = sorted(p.name for p in (reports / "figures").glob("*.png"))
    assert figs == ["01_training_curves.png", "02_confusion_matrix_test.png", "03_confusion_matrix_val_test.png",
                    "04_metrics_val_vs_test.png", "05_test_accuracy_by_crop.png", "06_val_confidence_threshold.png"]
    assert "02_confusion_matrix_test.png" in (reports / "figures" / "README.md").read_text()


def test_evaluate_refuses_changed_manifest(tmp_path: Path) -> None:
    cfg_path = synthetic_setup(tmp_path, epochs=1)
    add_test_split(cfg_path)
    assert train.main(["--config", str(cfg_path)]) == 0
    manifest = Path(yaml.safe_load(cfg_path.read_text())["dataset"]["manifest"])
    manifest.write_text(manifest.read_text() + "\n")
    assert evaluate.main(["--config", str(cfg_path), "--device", "cpu", "--num-workers", "0"]) == 2
