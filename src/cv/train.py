"""P2: fine-tune MobileNetV3-Small (ImageNet) on the AGM-HS manifest.

Reads only the train and val splits (test is left untouched for P3). Weighted cross-entropy
from the train class counts, AdamW, early stopping on val macro F1; the best epoch is saved
as ``<artifacts_dir>/best.pt`` with metadata (classes, preprocessing, val metrics, provenance).

Usage:
    python -m src.cv.train --config configs/cv.yaml --smoke   # one batch fwd/bwd + one val batch, no checkpoint
    python -m src.cv.train --config configs/cv.yaml

Exit codes: 0 = done, 1 = runtime check failed (CUDA unavailable, non-finite loss), 2 = bad input.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from src.cv.check_env import collect_system
from src.cv.config import DEFAULT_CONFIG, load_config, repo_path
from src.cv.data import ManifestDataset, read_manifest, split_rows
from src.cv.download import sha256_file
from src.cv.metrics import classification_metrics, confusion_matrix
from src.cv.model import build_model, save_checkpoint
from src.cv.prepare import git_state, rel
from src.cv.preprocess import build_transform

LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "train_macro_f1", "val_loss", "val_acc", "val_macro_f1",
               "val_f1_healthy", "val_f1_stressed", "seconds", "best"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False "
                           "(no silent CPU fallback; run python -m src.cv.check_env --require-cuda)")
    return torch.device(name)


def class_weights(counts: Sequence[int]) -> list[float]:
    """Inverse-frequency weights N / (K * n_c), so a balanced set gives all ones."""
    if min(counts) <= 0:
        raise ValueError(f"every class needs train samples, got counts {list(counts)}")
    n, k = sum(counts), len(counts)
    return [n / (k * c) for c in counts]


def make_loader(rows: Sequence[dict[str, Any]], transform: Any, batch_size: int, shuffle: bool,
                num_workers: int, seed: int, device: torch.device) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ManifestDataset(rows, transform), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=device.type == "cuda", generator=gen,
                      worker_init_fn=seed_worker, persistent_workers=num_workers > 0)


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> tuple[float, list[int], list[int]]:
    """One pass; trains when ``optimizer`` is given. Returns (mean loss, y_true, y_pred)."""
    training = optimizer is not None
    model.train(training)
    total, n, y_true, y_pred = 0.0, 0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()}")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
    return total / n, y_true, y_pred


def smoke_test(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, criterion: nn.Module,
               optimizer: torch.optim.Optimizer, device: torch.device, num_classes: int) -> dict[str, Any]:
    """One optimisation step on a train batch and one eval batch; raises on any inconsistency."""
    x, y = next(iter(train_loader))
    model.train()
    logits = model(x.to(device))
    if tuple(logits.shape) != (len(y), num_classes):
        raise AssertionError(f"logits shape {tuple(logits.shape)} != {(len(y), num_classes)}")
    loss = criterion(logits, y.to(device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads_finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    if not (torch.isfinite(loss).item() and grads_finite):
        raise FloatingPointError(f"loss={loss.item()} grads_finite={grads_finite}")
    optimizer.step()
    model.eval()
    with torch.no_grad():
        xv, _ = next(iter(val_loader))
        val_logits = model(xv.to(device))
    return {"batch_shape": list(x.shape), "x_mean": round(x.mean().item(), 4), "x_std": round(x.std().item(), 4),
            "loss": round(loss.item(), 4), "grads_finite": grads_finite, "val_logits_shape": list(val_logits.shape),
            "peak_gpu_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None}


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return collect_system().get("cpu") or platform.processor() or "cpu"


def compact(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "per_class", "confusion_matrix")
    return {k: m[k] for k in keys}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="override train.device (e.g. cpu for tests)")
    parser.add_argument("--smoke", action="store_true", help="one train + one val batch, then exit")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    classes, seed, tr = list(cfg["classes"]), int(cfg["seed"]), cfg["train"]
    seed_everything(seed)
    try:
        device = resolve_device(args.device or tr["device"])
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    manifest = repo_path(cfg["dataset"]["manifest"])
    try:
        rows = read_manifest(manifest, classes)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    train_rows, val_rows = split_rows(rows, "train"), split_rows(rows, "val")  # test is never loaded here
    counts = [sum(int(r["class_id"]) == c for r in train_rows) for c in range(len(classes))]
    if not val_rows or min(counts) == 0:
        print(f"ERROR: need train samples of every class and a val split (train counts {counts}, "
              f"val {len(val_rows)})", file=sys.stderr)
        return 2
    weights = class_weights(counts)

    model = build_model(len(classes), cfg["model"]["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]))
    bs, nw = int(tr["batch_size"]), int(tr["num_workers"])
    train_loader = make_loader(train_rows, build_transform(cfg, train=True), bs, True, nw, seed, device)
    val_loader = make_loader(val_rows, build_transform(cfg, train=False), bs, False, nw, seed, device)
    print(f"device={device} ({device_name(device)}) train={len(train_rows)} {dict(zip(classes, counts))} "
          f"val={len(val_rows)} class_weights={[round(w, 4) for w in weights]}")

    if args.smoke:
        try:
            result = smoke_test(model, train_loader, val_loader, criterion, optimizer, device, len(classes))
        except (AssertionError, FloatingPointError) as exc:
            print(f"SMOKE: FAIL {exc}", file=sys.stderr)
            return 1
        print(f"SMOKE: OK {json.dumps(result)}")
        return 0

    out_dir = repo_path(cfg["model"]["artifacts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    base_meta = {
        "model_version": cfg["model"]["version"], "arch": cfg["model"]["arch"],
        "pretrained": cfg["model"]["pretrained"], "classes": classes, "preprocess": cfg["preprocess"],
        "selection": "max val macro_f1", "train_class_counts": dict(zip(classes, counts)),
        "class_weights": weights, "manifest": {"path": rel(manifest), "sha256": sha256_file(manifest)},
        "dataset_revision": cfg["dataset"]["revision"], "seed": seed, "train_config": tr,
        "augment": cfg["augment"], "git": git_state(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "device": device_name(device),
    }

    log: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    bad_epochs, stopped_early, t_start = 0, False, time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(1, int(tr["epochs"]) + 1):
            t0 = time.time()
            tl, tt, tp = run_epoch(model, train_loader, criterion, device, optimizer)
            vl, vt, vp = run_epoch(model, val_loader, criterion, device)
            tm = classification_metrics(confusion_matrix(tt, tp, len(classes)), classes)
            vm = classification_metrics(confusion_matrix(vt, vp, len(classes)), classes)
            improved = best is None or vm["macro_f1"] > best["val_metrics"]["macro_f1"] + 1e-4
            if improved:
                best = {"epoch": epoch, "val_loss": vl, "val_metrics": compact(vm)}
                meta = {**base_meta, **best,
                        "created_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
                save_checkpoint(ckpt_path, model, meta)
                bad_epochs = 0
            else:
                bad_epochs += 1
            log.append({"epoch": epoch, "train_loss": round(tl, 5), "train_acc": round(tm["accuracy"], 5),
                        "train_macro_f1": round(tm["macro_f1"], 5), "val_loss": round(vl, 5),
                        "val_acc": round(vm["accuracy"], 5), "val_macro_f1": round(vm["macro_f1"], 5),
                        "val_f1_healthy": round(vm["per_class"][classes[0]]["f1"], 5),
                        "val_f1_stressed": round(vm["per_class"][classes[1]]["f1"], 5),
                        "seconds": round(time.time() - t0, 1), "best": int(improved)})
            print(" ".join(f"{k}={v}" for k, v in log[-1].items()), flush=True)
            if bad_epochs >= int(tr["early_stopping_patience"]):
                stopped_early = True
                break
    except FloatingPointError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    reports = repo_path(cfg["reports_dir"]) / "training"
    reports.mkdir(parents=True, exist_ok=True)
    for path in (out_dir / "train_log.csv", reports / "train_log.csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(log)
    shutil.copyfile(args.config, out_dir / "config.yaml")
    meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)["meta"]
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model_version": meta["model_version"], "device": meta["device"], "epochs_run": len(log),
        "stopped_early": stopped_early, "best_epoch": meta["epoch"], "best_val_loss": round(meta["val_loss"], 5),
        "best_val_metrics": meta["val_metrics"], "train_class_counts": meta["train_class_counts"],
        "val_size": len(val_rows), "class_weights": meta["class_weights"], "manifest": meta["manifest"],
        "dataset_revision": meta["dataset_revision"], "seed": seed, "train_config": tr, "git": meta["git"],
        "torch": meta["torch"], "torchvision": meta["torchvision"],
        "total_seconds": round(time.time() - t_start, 1),
        "peak_gpu_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
        "checkpoint": {"path": rel(ckpt_path), "sha256": sha256_file(ckpt_path),
                       "size_bytes": ckpt_path.stat().st_size},
    }
    (reports / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vm = meta["val_metrics"]
    print(f"best epoch {meta['epoch']}: val macro_f1={vm['macro_f1']:.4f} acc={vm['accuracy']:.4f}; "
          f"checkpoint {rel(ckpt_path)}; summary {rel(reports / 'training-summary.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
