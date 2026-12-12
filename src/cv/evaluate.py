"""P3: evaluate the best checkpoint on the held-out test split (once; nothing is tuned on test).

Checks that the checkpoint matches the config (classes, preprocessing) and the current manifest,
then scores val and test, and writes to ``<reports_dir>``:
  evaluation/metrics.json         val + test metrics, test accuracy per crop_type, confidence-threshold
                                  table on VAL, test at the fixed threshold, batch-1 latency
  evaluation/predictions_{val,test}.csv
  figures/*.png + figures/README.md   (src.cv.figures)
  previews/test_errors.jpg        misclassified test images (gitignored: dataset pixels)

Usage:
    python -m src.cv.evaluate --config configs/cv.yaml

Exit codes: 0 = done, 1 = runtime check failed (CUDA unavailable), 2 = checkpoint/config/manifest mismatch.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.cv import figures
from src.cv.config import DEFAULT_CONFIG, load_config, repo_path
from src.cv.data import ManifestDataset, read_manifest, split_rows
from src.cv.download import sha256_file
from src.cv.metrics import classification_metrics, confusion_matrix
from src.cv.model import load_checkpoint
from src.cv.prepare import contact_sheet, git_state, rel
from src.cv.preprocess import Preprocess
from src.cv.train import device_name, resolve_device

THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95


def predict_proba(model: torch.nn.Module, rows: Sequence[dict[str, Any]], pre: Preprocess,
                  device: torch.device, batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
    loader = DataLoader(ManifestDataset(rows, pre), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=np.float32)


def scores(y_true: Sequence[int], probs: np.ndarray, classes: Sequence[str]) -> dict[str, Any]:
    return classification_metrics(confusion_matrix(list(y_true), probs.argmax(1).tolist(), len(classes)), classes)


def threshold_table(y_true: Sequence[int], probs: np.ndarray, classes: Sequence[str],
                    thresholds: Sequence[float] = THRESHOLDS) -> list[dict[str, Any]]:
    """Per threshold: share of images kept (max prob >= t) and accuracy / macro F1 on the kept ones."""
    y = np.asarray(y_true)
    conf, pred = probs.max(1), probs.argmax(1)
    table = []
    for t in thresholds:
        keep = conf >= t
        m = classification_metrics(confusion_matrix(y[keep].tolist(), pred[keep].tolist(), len(classes)), classes)
        table.append({"threshold": t, "coverage": float(keep.mean()) if len(y) else 0.0, "n_kept": int(keep.sum()),
                      "n_unknown": int((~keep).sum()), "accuracy_kept": m["accuracy"], "macro_f1_kept": m["macro_f1"]})
    return table


def accuracy_by(rows: Sequence[dict[str, Any]], y_true: Sequence[int], y_pred: Sequence[int],
                key: str = "crop_type") -> list[dict[str, Any]]:
    """Accuracy and error count per value of ``key``, sorted by accuracy (ascending)."""
    groups: dict[str, list[bool]] = {}
    for r, t, p in zip(rows, y_true, y_pred):
        groups.setdefault(r[key], []).append(t == p)
    out = [{key: k, "n": len(v), "errors": v.count(False), "accuracy": sum(v) / len(v)} for k, v in groups.items()]
    return sorted(out, key=lambda d: (d["accuracy"], d[key]))


def measure_latency(model: torch.nn.Module, pre: Preprocess, paths: Sequence[Path], device: torch.device,
                    warmup: int = 20) -> dict[str, Any]:
    """Batch-1 wall time per image: decode JPEG bytes + preprocess + forward + softmax (+ GPU sync)."""
    blobs = [p.read_bytes() for p in paths]  # disk I/O excluded

    def once(data: bytes) -> None:
        with Image.open(io.BytesIO(data)) as im:
            x = pre(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            torch.softmax(model(x), dim=1).cpu()  # .cpu() synchronises CUDA

    for data in blobs[:warmup]:
        once(data)
    ms = []
    for data in blobs:
        t0 = time.perf_counter()
        once(data)
        ms.append((time.perf_counter() - t0) * 1000)
    ms.sort()
    return {"device": str(device), "device_name": device_name(device), "n": len(ms), "warmup": warmup,
            "median_ms": round(statistics.median(ms), 3), "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 3),
            "mean_ms": round(statistics.fmean(ms), 3), "torch_threads": torch.get_num_threads(),
            "includes": "jpeg decode + letterbox/normalise + forward + softmax"}


def write_predictions(path: Path, rows: Sequence[dict[str, Any]], probs: np.ndarray, classes: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "crop_type", "label", "pred", "confidence", *[f"p_{c}" for c in classes]])
        for r, p in zip(rows, probs):
            w.writerow([r["image_id"], r["crop_type"], r["label"], classes[int(p.argmax())], f"{p.max():.4f}",
                        *[f"{v:.4f}" for v in p]])


def error_sheet(path: Path, rows: Sequence[dict[str, Any]], probs: np.ndarray, classes: Sequence[str],
                limit: int = 48) -> int:
    """Misclassified images, most confident mistakes first; caption = true>pred confidence."""
    wrong = [i for i, (r, p) in enumerate(zip(rows, probs)) if classes[int(p.argmax())] != r["label"]]
    wrong.sort(key=lambda i: -probs[i].max())
    tiles = [(repo_path(rows[i]["path"]).read_bytes(),
              f"{rows[i]['label'][:4]}>{classes[int(probs[i].argmax())][:4]} {probs[i].max():.2f} {rows[i]['crop_type']}")
             for i in wrong[:limit]]
    if tiles:
        path.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(tiles).save(path, quality=90)
    return len(wrong)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="override train.device for scoring (latency is measured on it and on CPU)")
    parser.add_argument("--latency-n", type=int, default=200, help="test images timed per device")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    classes = list(cfg["classes"])
    try:
        device = resolve_device(args.device or cfg["train"]["device"])
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    ckpt = repo_path(cfg["model"]["artifacts_dir"]) / "best.pt"
    manifest = repo_path(cfg["dataset"]["manifest"])
    if not ckpt.is_file():
        print(f"ERROR: {rel(ckpt)} not found — run python -m src.cv.train first", file=sys.stderr)
        return 2
    model, meta = load_checkpoint(ckpt, device)
    problems = []
    if meta["classes"] != classes:
        problems.append(f"checkpoint classes {meta['classes']} != config {classes}")
    if meta["preprocess"] != cfg["preprocess"]:
        problems.append("checkpoint preprocess differs from config preprocess")
    if meta["manifest"]["sha256"] != sha256_file(manifest):
        problems.append("manifest changed since training (sha256 differs): retrain or restore the manifest")
    if problems:
        print("ERROR: " + "; ".join(problems), file=sys.stderr)
        return 2

    rows = read_manifest(manifest, classes)
    val_rows, test_rows = split_rows(rows, "val"), split_rows(rows, "test")
    pre = Preprocess(meta["preprocess"])
    nw = int(cfg["train"]["num_workers"]) if args.num_workers is None else args.num_workers
    out = repo_path(cfg["reports_dir"])
    thr = float(cfg["inference"]["confidence_threshold"])

    result: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_state(), "model_version": meta["model_version"], "checkpoint_epoch": meta["epoch"],
        "checkpoint": {"path": rel(ckpt), "sha256": sha256_file(ckpt)}, "manifest": meta["manifest"],
        "dataset_revision": meta["dataset_revision"], "classes": classes, "confidence_threshold": thr,
    }
    for split, split_rows_ in (("val", val_rows), ("test", test_rows)):
        y = [int(r["class_id"]) for r in split_rows_]
        probs = predict_proba(model, split_rows_, pre, device, num_workers=nw)
        write_predictions(out / "evaluation" / f"predictions_{split}.csv", split_rows_, probs, classes)
        result[split] = scores(y, probs, classes)
        if split == "val":
            result["val_threshold_table"] = threshold_table(y, probs, classes)
        else:
            result["test_at_threshold"] = threshold_table(y, probs, classes, [thr])[0]
            result["test_by_crop"] = accuracy_by(split_rows_, y, probs.argmax(1).tolist())
            result["test_errors"] = error_sheet(out / "previews" / "test_errors.jpg", split_rows_, probs, classes)

    paths = [repo_path(r["path"]) for r in test_rows[: args.latency_n]]
    result["latency"] = [measure_latency(model, pre, paths, device)]
    if device.type != "cpu":
        cpu_model, _ = load_checkpoint(ckpt, "cpu")
        result["latency"].append(measure_latency(cpu_model, pre, paths, torch.device("cpu")))

    (out / "evaluation").mkdir(parents=True, exist_ok=True)
    (out / "evaluation" / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    figures.render_all(cfg)

    t = result["test"]
    print(f"test n={t['n']} acc={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} cm={t['confusion_matrix']} "
          f"errors={result['test_errors']}")
    for lat in result["latency"]:
        print(f"latency {lat['device']} ({lat['device_name']}): median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms")
    print(f"metrics {rel(out / 'evaluation' / 'metrics.json')}; figures {rel(out / 'figures')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
