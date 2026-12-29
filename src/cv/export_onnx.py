"""P5: export best.pt to ONNX and check parity with PyTorch (run on the training machine).

Writes ``<artifacts_dir>/model.onnx`` (static input [1, 3, S, S] -> logits [1, 2]) and
``model.onnx.json`` (classes, preprocessing, model version, sha256 of the checkpoint and of the
ONNX file). Parity: for every val + test image, PyTorch (``Preprocess`` + best.pt) is compared with
ONNX Runtime (``preprocess_np`` + model.onnx) on the CPU: input arrays, probabilities and predicted
class. The report goes to ``<reports_dir>/pi/onnx-parity.json``; the ONNX Runtime probabilities of
the test split go to ``<reports_dir>/pi/onnx_reference_test.csv`` — the reference the Raspberry Pi
benchmark compares against (the P3 predictions came from the GPU, where TF32 convolutions differ
from CPU float32 by up to ~7e-3).

Usage:
    python -m src.cv.export_onnx --config configs/cv.yaml

Exit codes: 0 = exported and parity PASS, 1 = parity FAIL, 2 = missing input.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.cv.config import DEFAULT_CONFIG, load_config, repo_path
from src.cv.data import read_manifest, split_rows
from src.cv.download import sha256_file
from src.cv.model import load_checkpoint
from src.cv.predict import OnnxEngine
from src.cv.prepare import git_state, rel
from src.cv.preprocess import Preprocess
from src.cv.preprocess_np import softmax, to_input_array

OPSET = 18
MAX_PROB_DIFF = 1e-4      # PASS tolerances (float32 CPU vs CPU)
MAX_INPUT_DIFF = 1e-5


def export_model(model: torch.nn.Module, path: Path, input_size: int, opset: int = OPSET) -> None:
    """Export an eval-mode classifier with a static [1, 3, S, S] float32 input named ``input``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, input_size, input_size)
    torch.onnx.export(model.eval(), (dummy,), str(path), input_names=["input"], output_names=["logits"],
                      opset_version=opset, dynamo=True, external_data=False)
    import onnx

    onnx.checker.check_model(onnx.load(str(path)))


def write_meta(onnx_path: Path, meta: dict[str, Any], checkpoint: Path, opset: int = OPSET) -> dict[str, Any]:
    info = {
        "model_version": meta["model_version"], "classes": meta["classes"], "preprocess": meta["preprocess"],
        "arch": meta.get("arch"), "epoch": meta.get("epoch"), "opset": opset,
        "input": {"name": "input", "shape": [1, 3, meta["preprocess"]["input_size"], meta["preprocess"]["input_size"]],
                  "dtype": "float32"},
        "output": {"name": "logits", "shape": [1, len(meta["classes"])]},
        "source_checkpoint_sha256": sha256_file(checkpoint), "onnx_sha256": sha256_file(onnx_path),
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch": str(torch.__version__),
    }
    Path(f"{onnx_path}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def parity(model: torch.nn.Module, engine: OnnxEngine, pre: Preprocess,
           rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[Any]]:
    """Compare PyTorch and ONNX Runtime on the same images (both on CPU).

    The two runtimes run one after the other, not interleaved per image: interleaving makes the
    torch and ONNX Runtime thread pools fight for the cores (measured: 6 min instead of ~1 min).
    """
    def load(r: dict[str, Any]) -> Image.Image:
        with Image.open(repo_path(r["path"])) as im:
            return im.convert("RGB")

    max_in, torch_probs = 0.0, []
    with torch.no_grad():
        for r in rows:
            img = load(r)
            x_t = pre(img)
            max_in = max(max_in, float(np.abs(x_t.numpy() - to_input_array(img, engine.meta["preprocess"])).max()))
            torch_probs.append(torch.softmax(model(x_t.unsqueeze(0)), dim=1)[0].numpy())
    max_prob, disagree, onnx_probs = 0.0, [], []
    for r, p_t in zip(rows, torch_probs):
        x_n = to_input_array(load(r), engine.meta["preprocess"])
        p_o = softmax(engine.session.run(None, {engine.input_name: x_n[None]})[0][0])
        onnx_probs.append(p_o)
        max_prob = max(max_prob, float(np.abs(p_t - p_o).max()))
        if int(p_t.argmax()) != int(p_o.argmax()):
            disagree.append(r["image_id"])
    return ({"n": len(rows), "max_abs_input_diff": max_in, "max_abs_prob_diff": max_prob,
             "class_disagreements": len(disagree), "disagreeing_ids": disagree[:20]}, onnx_probs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    artifacts = repo_path(cfg["model"]["artifacts_dir"])
    ckpt, onnx_path = artifacts / "best.pt", artifacts / "model.onnx"
    if not ckpt.is_file():
        print(f"ERROR: {rel(ckpt)} not found — run python -m src.cv.train first", file=sys.stderr)
        return 2

    model, meta = load_checkpoint(ckpt, "cpu")
    export_model(model, onnx_path, int(meta["preprocess"]["input_size"]))
    info = write_meta(onnx_path, meta, ckpt)
    engine = OnnxEngine(onnx_path, threads=int(cfg["inference"].get("onnx_threads", 0)))

    rows = read_manifest(repo_path(cfg["dataset"]["manifest"]), list(cfg["classes"]))
    rows = split_rows(rows, "val") + split_rows(rows, "test")
    result, onnx_probs = parity(model, engine, Preprocess(meta["preprocess"]), rows)
    ok = (result["class_disagreements"] == 0 and result["max_abs_prob_diff"] <= MAX_PROB_DIFF
          and result["max_abs_input_diff"] <= MAX_INPUT_DIFF)
    report = {
        "status": "PASS" if ok else "FAIL", "splits": ["val", "test"], **result,
        "tolerance": {"max_abs_prob_diff": MAX_PROB_DIFF, "max_abs_input_diff": MAX_INPUT_DIFF},
        "onnx": {"path": rel(onnx_path), "sha256": info["onnx_sha256"], "size_bytes": onnx_path.stat().st_size,
                 "opset": info["opset"]},
        "checkpoint": {"path": rel(ckpt), "sha256": info["source_checkpoint_sha256"]},
        "model_version": info["model_version"], "torch": info["torch"], "onnxruntime": engine.device_name,
        "git": git_state(), "generated_at_utc": info["exported_at_utc"],
    }
    out = repo_path(cfg["reports_dir"]) / "pi" / "onnx-parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ref = out.parent / "onnx_reference_test.csv"
    with open(ref, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", *[f"p_{c}" for c in meta["classes"]]])
        for r, p in zip(rows, onnx_probs):
            if r["split"] == "test":
                w.writerow([r["image_id"], *[f"{v:.6f}" for v in p]])
    print(f"PARITY: {report['status']} n={result['n']} disagreements={result['class_disagreements']} "
          f"max_prob_diff={result['max_abs_prob_diff']:.2e} max_input_diff={result['max_abs_input_diff']:.2e}")
    print(f"onnx {rel(onnx_path)} ({report['onnx']['size_bytes']} bytes); report {rel(out)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
