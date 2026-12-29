"""P5: on-device benchmark + agreement check (torch-free with --backend onnx; run on the Raspberry Pi).

For every test-split image it runs the same path as the API (``Predictor.predict_bytes``: decode ->
ROI -> quality check -> preprocessing -> model) and compares the probabilities with the ONNX Runtime
reference computed on the laptop CPU (``reports/cv/pi/onnx_reference_test.csv``, written by
src.cv.export_onnx). Class flips against the P3 PyTorch/GPU predictions are reported for information.
It then times batch-1 predictions on the test images (120x120) and on camera-sized JPEGs
(AGM-HS images upscaled to 800x600: decode cost of an ESP32-CAM SVGA frame; timing only), and
records the hardware (Pi model, CPU temperature, throttling flags).

Writes ``<reports_dir>/pi/benchmark-<tag>.json`` (tag: raspberry-pi-4 / machine type).

Usage:
    python -m src.cv.benchmark --config configs/cv.yaml --backend onnx [--n 300] [--threads 4]

Exit codes: 0 = agreement PASS, 1 = agreement FAIL, 2 = missing model / images / reference.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.cv.config import DEFAULT_CONFIG, REPO_ROOT, load_config, repo_path
from src.cv.predict import Predictor

MAX_PROB_DIFF = 1e-3       # vs the laptop ONNX Runtime reference (x86 vs ARM kernels, 6-decimal CSV)
AMBIGUOUS_BELOW = 0.51     # a class flip is only tolerated when the reference was this close to 50/50
CAMERA_SIZE = (800, 600)   # ESP32-CAM firmware default (SVGA)


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip("\x00\n ")
    except OSError:
        return None


def cpu_temp_c() -> float | None:
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(raw) / 1000, 1) if raw and raw.isdigit() else None


def throttled() -> str | None:
    """``vcgencmd get_throttled`` on a Raspberry Pi (0x0 = never throttled/under-voltage)."""
    if shutil.which("vcgencmd") is None:
        return None
    p = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False)
    return p.stdout.strip() if p.returncode == 0 else None


def device_info() -> dict[str, Any]:
    os_name = None
    for line in (_read("/etc/os-release") or "").splitlines():
        if line.startswith("PRETTY_NAME="):
            os_name = line.split("=", 1)[1].strip('"')
    cpu = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith(("model name", "Model")):
            cpu = line.split(":", 1)[1].strip()
            break
    mem_kib = next((int(line.split()[1]) for line in (_read("/proc/meminfo") or "").splitlines()
                    if line.startswith("MemTotal:")), None)
    return {"board": _read("/proc/device-tree/model"), "machine": platform.machine(), "cpu": cpu,
            "cores": os.cpu_count(), "ram_gib": round(mem_kib / 1024 / 1024, 1) if mem_kib else None,
            "os": os_name, "kernel": platform.release(), "python": platform.python_version()}


def device_tag(info: dict[str, Any]) -> str:
    board = (info.get("board") or "").lower()
    if "raspberry pi" in board:
        return "-".join(board.replace("model", "").split()[:3])  # e.g. raspberry-pi-4
    return info["machine"]


def load_reference(path: Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def camera_sized_jpegs(blobs: list[bytes]) -> list[bytes]:
    """Upscale test images to the camera frame size and re-encode (timing of a realistic decode only)."""
    import io

    from PIL import Image

    out = []
    for data in blobs:
        with Image.open(io.BytesIO(data)) as im:
            buf = io.BytesIO()
            im.convert("RGB").resize(CAMERA_SIZE, Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=88)
        out.append(buf.getvalue())
    return out


def summarize(ms: list[float]) -> dict[str, float]:
    ms = sorted(ms)
    return {"n": len(ms), "median": round(statistics.median(ms), 2), "p95": round(ms[int(0.95 * (len(ms) - 1))], 2),
            "mean": round(statistics.fmean(ms), 2), "max": round(ms[-1], 2)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--backend", choices=["torch", "onnx"], default="onnx")
    parser.add_argument("--threads", type=int, help="override inference.onnx_threads")
    parser.add_argument("--n", type=int, default=300, help="images timed for latency (after the agreement pass)")
    parser.add_argument("--out", type=Path, help="report path (default <reports_dir>/pi/benchmark-<tag>.json)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.threads is not None:
        cfg["inference"]["onnx_threads"] = args.threads
    reference_path = REPO_ROOT / "reports" / "cv" / "pi" / "onnx_reference_test.csv"
    p3_path = REPO_ROOT / "reports" / "cv" / "evaluation" / "predictions_test.csv"
    manifest = repo_path(cfg["dataset"]["manifest"])
    for path in (reference_path, p3_path):
        if not path.is_file():
            print(f"ERROR: reference {path} missing (committed with P3/P5)", file=sys.stderr)
            return 2
    with open(manifest, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    missing = [r["path"] for r in rows if not repo_path(r["path"]).is_file()]
    if missing:
        print(f"ERROR: {len(missing)} test images missing (e.g. {missing[0]}) — run python -m src.cv.download "
              "and python -m src.cv.prepare first", file=sys.stderr)
        return 2
    try:
        predictor = Predictor.from_config(cfg, backend=args.backend)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    info = device_info()
    temp_start = cpu_temp_c()
    reference, p3 = load_reference(reference_path), load_reference(p3_path)
    blobs = {r["image_id"]: repo_path(r["path"]).read_bytes() for r in rows}  # disk I/O excluded from timing

    # 1) agreement on the whole test split: probabilities vs the laptop ONNX reference, classes vs P3
    flips, ambiguous_flips, max_diff, p3_flips = [], 0, 0.0, 0
    for r in rows:
        pred = predictor.predict_bytes(blobs[r["image_id"]])
        probs = pred.probabilities
        ref = {c: float(reference[r["image_id"]][f"p_{c}"]) for c in predictor.classes}
        max_diff = max(max_diff, max(abs(probs[c] - ref[c]) for c in predictor.classes))
        if max(probs, key=probs.get) != max(ref, key=ref.get):
            if max(ref.values()) < AMBIGUOUS_BELOW:
                ambiguous_flips += 1
            else:
                flips.append(r["image_id"])
        p3_flips += max(probs, key=probs.get) != p3[r["image_id"]]["pred"]
    # 2) latency, batch 1, same path as the API (warm: the agreement pass already ran)
    timed = [blobs[r["image_id"]] for r in rows[: args.n]]
    latencies = [predictor.predict_bytes(b).latency_ms for b in timed]
    camera = [predictor.predict_bytes(b).latency_ms for b in camera_sized_jpegs(timed[:100])]
    temp_end = cpu_temp_c()
    ok = not flips and max_diff <= MAX_PROB_DIFF

    import importlib.metadata as md

    report = {
        "status": "PASS" if ok else "FAIL",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": info, "backend": args.backend, "engine": predictor.device,
        "packages": {p: md.version(p) for p in ("numpy", "pillow", "onnxruntime") if _installed(p)},
        "model_version": predictor.model_version,
        "agreement": {"reference": "reports/cv/pi/onnx_reference_test.csv (ONNX Runtime, laptop CPU)",
                      "n": len(rows), "class_flips": len(flips), "flipped_ids": flips[:20],
                      "ambiguous_flips_tolerated": ambiguous_flips, "max_abs_prob_diff": round(max_diff, 6),
                      "tolerance": {"max_abs_prob_diff": MAX_PROB_DIFF, "ambiguous_below": AMBIGUOUS_BELOW},
                      "class_flips_vs_p3_gpu": p3_flips},
        "latency_ms": {**summarize(latencies), "images": "AGM-HS test JPEGs (120x120)",
                       "includes": "jpeg decode + ROI + quality check + preprocessing + model (Predictor.latency_ms)"},
        "latency_ms_camera_size": {**summarize(camera), "images": "AGM-HS test images upscaled to 800x600 JPEG "
                                                                   "(decode cost of an ESP32-CAM SVGA frame; timing only)"},
        "cpu_temp_c": {"start": temp_start, "end": temp_end}, "throttled": throttled(),
    }
    out = args.out or repo_path(cfg["reports_dir"]) / "pi" / f"benchmark-{device_tag(info)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lat, cam = report["latency_ms"], report["latency_ms_camera_size"]
    print(f"AGREEMENT: {report['status']} n={len(rows)} flips={len(flips)} (ambiguous tolerated {ambiguous_flips}) "
          f"max_prob_diff={max_diff:.2e}; class flips vs P3 (GPU) {p3_flips}")
    print(f"LATENCY ({predictor.device}, {info['board'] or info['cpu']}): 120x120 median {lat['median']} ms, "
          f"p95 {lat['p95']} ms; 800x600 median {cam['median']} ms, p95 {cam['p95']} ms; "
          f"CPU temp {temp_start} -> {temp_end} °C; throttled={report['throttled']}")
    print(f"report {out}")
    return 0 if ok else 1


def _installed(dist: str) -> bool:
    import importlib.metadata as md

    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


if __name__ == "__main__":
    sys.exit(main())
