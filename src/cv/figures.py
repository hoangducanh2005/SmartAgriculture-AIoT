"""Report figures (static PNG, light theme) + a README with the numbers behind every figure.

Reads only saved results: <reports_dir>/training/{train_log.csv,training-summary.json} and
<reports_dir>/evaluation/metrics.json, so figures can be re-rendered without the model.

Colour = entity, identical in every figure: test #257de0, val #f47230, train #00b894 (dataviz
validator, light mode, all pairs: PASS; orange/aqua < 3:1 contrast on white, hence direct labels
and the tables in figures/README.md). Confusion matrices use one blue ramp (sequential).

Usage:
    python -m src.cv.figures --config configs/cv.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from src.cv.config import DEFAULT_CONFIG, load_config, repo_path  # noqa: E402

COLORS = {"test": "#257de0", "val": "#f47230", "train": "#00b894"}
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_sequential", BLUE_RAMP)
REF_DASH = (0, (4, 3))
DPI = 200


def _setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
        "legend.labelcolor": INK2, "legend.fontsize": 8,
    })


def _style(ax: plt.Axes, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _ink_on(rgba: Sequence[float]) -> str:
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3])
    return SURFACE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.35 else INK


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def training_curves(log: Sequence[dict[str, Any]], best_epoch: int, path: Path) -> None:
    epochs = [int(r["epoch"]) for r in log]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, metric, title in ((axes[0], "loss", "Loss (weighted cross-entropy)"), (axes[1], "macro_f1", "Macro F1")):
        for split in ("train", "val"):
            ys = [float(r[f"{split}_{metric}"]) for r in log]
            ax.plot(epochs, ys, color=COLORS[split], lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=1.2,
                    solid_capstyle="round", solid_joinstyle="round", label=split)
            ax.annotate(f"{split} {ys[-1]:.3f}", (epochs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        best_val = float(log[best_epoch - 1][f"val_{metric}"])
        ax.axvline(best_epoch, color=INK2, lw=1.1, ls=REF_DASH, zorder=1)
        ax.annotate(f"best epoch {best_epoch}\nval {best_val:.3f}", (best_epoch, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", va="top", fontsize=8, color=INK2)
        ax.set_xticks(epochs)
        ax.set_xlim(epochs[0] - 0.4, epochs[-1] + 1.9)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        _style(ax)
    axes[0].legend(loc="lower left")
    fig.text(0.0, 1.02, "Train MobileNetV3-Small trên AGM-HS: checkpoint chọn theo val macro F1 (early stopping, patience 4)",
             fontsize=8.5, color=INK2, transform=fig.transFigure)
    fig.tight_layout()
    _save(fig, path)


def confusion_matrices(panels: Sequence[tuple[str, list[list[int]]]], classes: Sequence[str], path: Path) -> None:
    k = len(classes)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 1.0, 3.4), squeeze=False)
    im = None
    for idx, (ax, (title, cm)) in enumerate(zip(axes[0], panels)):
        arr = np.asarray(cm, dtype=float)
        rows = arr / np.maximum(arr.sum(1, keepdims=True), 1)
        im = ax.imshow(rows, cmap=CMAP, vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{int(arr[i, j])}\n{rows[i, j]:.1%}", ha="center", va="center", fontsize=10,
                        color=_ink_on(CMAP(rows[i, j])), linespacing=1.4)
        ax.set_xticks(range(k), classes)
        ax.set_yticks(range(k), classes if idx == 0 else [""] * k)  # rows shared with the first panel
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=3)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thật" if idx == 0 else "")
        ax.set_title(f"{title} (n={int(arr.sum())})")
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.04)
    cbar.set_label("Tỉ lệ theo hàng (= recall của nhãn thật)", color=INK2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors=INK2)
    _save(fig, path)


def metric_comparison(val: dict[str, Any], test: dict[str, Any], classes: Sequence[str], path: Path) -> None:
    """Dot plot (close values): one row per metric, val and test dots joined by a hairline."""
    rows = [("Accuracy", lambda m: m["accuracy"]), ("Macro F1", lambda m: m["macro_f1"])]
    for c in classes:
        for name in ("precision", "recall", "f1"):
            rows.append((f"{c} · {name.capitalize() if name != 'f1' else 'F1'}",
                         lambda m, c=c, name=name: m["per_class"][c][name]))
    labels = [r[0] for r in rows][::-1]
    v = [r[1](val) for r in rows][::-1]
    t = [r[1](test) for r in rows][::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.hlines(y, np.minimum(v, t), np.maximum(v, t), color=AXIS, lw=1.2, zorder=1)
    for split, xs in (("val", v), ("test", t)):
        ax.scatter(xs, y, s=46, color=COLORS[split], edgecolor=SURFACE, linewidth=1.4, zorder=3, label=split)
    for yi, tv, vv in zip(y, t, v):
        ax.annotate(f"{tv:.3f}", (max(tv, vv), yi), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    ax.set_yticks(y, labels)
    lo = min(min(v), min(t))
    ax.set_xlim(max(0.0, np.floor((lo - 0.03) * 20) / 20), 1.0)
    ax.set_xlabel("Giá trị (nhãn số = test)")
    ax.set_title(f"Val (n={val['n']}) và test (n={test['n']}), checkpoint tốt nhất")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    _style(ax, grid="x")
    _save(fig, path)


def accuracy_by_crop(per_crop: Sequence[dict[str, Any]], overall: float, path: Path) -> None:
    items = list(per_crop)[::-1]  # worst at the top
    y = np.arange(len(items))
    acc = [d["accuracy"] for d in items]
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(items) + 1.2))
    ax.barh(y, acc, height=0.5, color=COLORS["test"], zorder=2)
    for yi, d in zip(y, items):
        ax.annotate(f"{d['accuracy']:.3f}", (d["accuracy"], yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2, zorder=4,
                    bbox={"boxstyle": "square,pad=0.15", "fc": SURFACE, "ec": "none"})  # sits over the ref line
    ax.axvline(overall, color=INK2, lw=1.1, ls=REF_DASH, zorder=3)
    ax.annotate(f"toàn bộ test {overall:.3f}", (overall, 1.0), xycoords=("data", "axes fraction"), xytext=(-4, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(y, [f"{d['crop_type']} (n={d['n']})" for d in items])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Accuracy trên test")
    ax.set_title("Accuracy theo crop_type trên test (n nhỏ → dao động lớn)", pad=14)
    _style(ax, grid="x")
    _save(fig, path)


def threshold_curves(table: Sequence[dict[str, Any]], threshold: float, path: Path) -> None:
    ts = [d["threshold"] for d in table]
    at = min(table, key=lambda d: abs(d["threshold"] - threshold))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for ax, key, title in ((axes[0], "coverage", "Val: tỉ lệ ảnh được kết luận (max softmax ≥ ngưỡng)"),
                           (axes[1], "accuracy_kept", "Val: accuracy trên các ảnh được kết luận")):
        ys = [d[key] for d in table]
        ax.plot(ts, ys, color=COLORS["val"], lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=1.2,
                solid_capstyle="round", solid_joinstyle="round")
        ax.axvline(threshold, color=INK2, lw=1.1, ls=REF_DASH, zorder=1)
        ax.annotate(f"ngưỡng {threshold:g}: {at[key]:.1%}", (threshold, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", va="top", fontsize=8, color=INK2)
        ax.annotate(f"{ys[-1]:.1%}", (ts[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
        ax.set_xticks(ts, [f"{t:.2f}" for t in ts])
        ax.set_xlim(ts[0] - 0.02, ts[-1] + 0.07)
        ax.set_xlabel("Ngưỡng confidence")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(title, fontsize=9)
        _style(ax)
    fig.tight_layout()
    _save(fig, path)


# ----------------------------------------------------------------------------- README (table view)


def _pct(x: float) -> str:
    return f"{x:.3f}"


def write_index(path: Path, log: Sequence[dict[str, Any]], summary: dict[str, Any], m: dict[str, Any]) -> None:
    classes = m["classes"]
    val, test = m["val"], m["test"]
    L = [
        "# Biểu đồ kết quả train / test", "",
        "_Sinh bởi `python -m src.cv.figures` từ `reports/cv/training/` và `reports/cv/evaluation/metrics.json`; "
        "không sửa tay._", "",
        f"Model `{m['model_version']}`, checkpoint epoch {m['checkpoint_epoch']} (sha256 `{m['checkpoint']['sha256'][:12]}…`), "
        f"manifest sha256 `{m['manifest']['sha256'][:12]}…`, dataset revision `{m['dataset_revision'][:10]}`.",
        "Màu cố định theo tập dữ liệu: **test** xanh dương, **val** cam, **train** xanh ngọc.", "",
        "## 1. Quá trình train — `01_training_curves.png`", "", "![](01_training_curves.png)", "",
        "| epoch | train loss | val loss | train macro F1 | val macro F1 | val acc | best |", "|---|---|---|---|---|---|---|",
        *[f"| {r['epoch']} | {r['train_loss']} | {r['val_loss']} | {r['train_macro_f1']} | {r['val_macro_f1']} | "
          f"{r['val_acc']} | {'✓' if r['best'] == '1' else ''} |" for r in log], "",
        f"Early stopping sau {summary['epochs_run']} epoch; chọn epoch {summary['best_epoch']} theo val macro F1. "
        f"Train {summary['total_seconds']} s trên {summary['device']}.", "",
        "## 2. Confusion matrix — `02_confusion_matrix_test.png`, `03_confusion_matrix_val_test.png`", "",
        "![](02_confusion_matrix_test.png)", "", "![](03_confusion_matrix_val_test.png)", "",
        "Hàng = nhãn thật, cột = dự đoán.", "",
        "| tập | thật \\ dự đoán | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes),
        *[f"| {name} | {classes[i]} | " + " | ".join(str(v) for v in row) + " |"
          for name, mm in (("val", val), ("test", test)) for i, row in enumerate(mm["confusion_matrix"])], "",
        "## 3. Metrics val vs test — `04_metrics_val_vs_test.png`", "", "![](04_metrics_val_vs_test.png)", "",
        "| metric | val | test |", "|---|---|---|",
        f"| Accuracy | {_pct(val['accuracy'])} | {_pct(test['accuracy'])} |",
        f"| Macro F1 | {_pct(val['macro_f1'])} | {_pct(test['macro_f1'])} |",
        f"| Macro precision | {_pct(val['macro_precision'])} | {_pct(test['macro_precision'])} |",
        f"| Macro recall | {_pct(val['macro_recall'])} | {_pct(test['macro_recall'])} |",
        *[f"| {c} {k} | {_pct(val['per_class'][c][k])} | {_pct(test['per_class'][c][k])} |"
          for c in classes for k in ("precision", "recall", "f1")],
        *[f"| {c} support | {val['per_class'][c]['support']} | {test['per_class'][c]['support']} |" for c in classes], "",
        "Val đã được dùng để chọn checkpoint nên lạc quan; **test** là ước lượng không chệch trên AGM-HS.", "",
        "## 4. Accuracy theo crop_type (test) — `05_test_accuracy_by_crop.png`", "",
        "![](05_test_accuracy_by_crop.png)", "",
        "| crop_type | n | lỗi | accuracy |", "|---|---|---|---|",
        *[f"| {d['crop_type']} | {d['n']} | {d['errors']} | {_pct(d['accuracy'])} |" for d in m["test_by_crop"]], "",
        "## 5. Ngưỡng confidence (val) — `06_val_confidence_threshold.png`", "",
        "![](06_val_confidence_threshold.png)", "",
        "| ngưỡng | tỉ lệ được kết luận | số `unknown` | accuracy (được kết luận) | macro F1 (được kết luận) |",
        "|---|---|---|---|---|",
        *[f"| {d['threshold']:.2f} | {d['coverage']:.1%} | {d['n_unknown']} | {_pct(d['accuracy_kept'])} | "
          f"{_pct(d['macro_f1_kept'])} |" for d in m["val_threshold_table"]], "",
        f"Test tại ngưỡng cố định {m['confidence_threshold']:g}: {m['test_at_threshold']['coverage']:.1%} ảnh được kết luận "
        f"({m['test_at_threshold']['n_unknown']} `unknown`), accuracy trên phần đó "
        f"{_pct(m['test_at_threshold']['accuracy_kept'])}. Softmax không phải xác suất đã hiệu chuẩn.", "",
        "## 6. Latency batch 1 (decode JPEG + tiền xử lý + model + softmax)", "",
        "| thiết bị | n | median ms | p95 ms | mean ms |", "|---|---|---|---|---|",
        *[f"| {d['device_name']} ({d['device']}, {d['torch_threads']} threads) | {d['n']} | {d['median_ms']} | "
          f"{d['p95_ms']} | {d['mean_ms']} |" for d in m["latency"]], "",
        "## Giới hạn", "",
        "- Số liệu chỉ trên AGM-HS (một vertical farm, patch 120×120 cận cảnh). Chưa kiểm chứng trên ảnh ESP32-CAM thật.",
        f"- {m['test_errors']} ảnh test bị dự đoán sai; ảnh minh họa ở `reports/cv/previews/test_errors.jpg` "
        "(chỉ có trên máy, gitignored vì chứa pixel dataset).", "",
    ]
    path.write_text("\n".join(L), encoding="utf-8")


def render_all(cfg: dict[str, Any]) -> Path:
    _setup()
    reports = repo_path(cfg["reports_dir"])
    with open(reports / "training" / "train_log.csv", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    summary = json.loads((reports / "training" / "training-summary.json").read_text(encoding="utf-8"))
    m = json.loads((reports / "evaluation" / "metrics.json").read_text(encoding="utf-8"))
    out = reports / "figures"
    out.mkdir(parents=True, exist_ok=True)
    classes = m["classes"]
    training_curves(log, int(summary["best_epoch"]), out / "01_training_curves.png")
    confusion_matrices([("Test", m["test"]["confusion_matrix"])], classes, out / "02_confusion_matrix_test.png")
    confusion_matrices([("Val", m["val"]["confusion_matrix"]), ("Test", m["test"]["confusion_matrix"])], classes,
                       out / "03_confusion_matrix_val_test.png")
    metric_comparison(m["val"], m["test"], classes, out / "04_metrics_val_vs_test.png")
    accuracy_by_crop(m["test_by_crop"], m["test"]["accuracy"], out / "05_test_accuracy_by_crop.png")
    threshold_curves(m["val_threshold_table"], m["confidence_threshold"], out / "06_val_confidence_threshold.png")
    write_index(out / "README.md", log, summary, m)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    out = render_all(load_config(args.config))
    print(f"figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
