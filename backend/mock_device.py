"""Mock ESP32 + ESP32-CAM for demos and load tests (no hardware, no real pump).

Each cycle the "ESP32" posts a simulated sensor reading and the "ESP32-CAM" uploads the next
image. The simulated soil dries a little every cycle; when it falls below the device's own
threshold the mock *device* waters itself (local rule, as on real firmware) — the server is
never asked and never sends a pump command.

Images come from a manifest split (default: test, local files) or a directory of JPEG/PNG.

Usage:
    python -m backend.mock_device --url http://127.0.0.1:8000 --plant-id pot1 --count 20
    python -m backend.mock_device --count 200 --concurrency 4 --no-sensors   # load test of /api/cv/predict
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import httpx

from src.cv.config import DEFAULT_CONFIG, load_config, repo_path


def image_paths(split: str, images_dir: Path | None) -> list[Path]:
    if images_dir is not None:
        return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    manifest = repo_path(load_config(DEFAULT_CONFIG)["dataset"]["manifest"])
    with open(manifest, encoding="utf-8") as f:
        return [repo_path(r["path"]) for r in csv.DictReader(f) if r["split"] == split]


class SoilSim:
    """Soil moisture that dries each cycle; the device waters locally below its own threshold."""

    def __init__(self, start: float, threshold: float, seed: int) -> None:
        self.value, self.threshold, self.rng = start, threshold, random.Random(seed)
        self.local_waterings = 0

    def step(self) -> float:
        self.value -= self.rng.uniform(0.5, 2.5)
        if self.value < self.threshold:  # device-local rule (max pump time / cooldown live in firmware)
            self.value += 25.0
            self.local_waterings += 1
        return round(max(0.0, min(100.0, self.value)), 1)


def post_image(client: httpx.Client, path: Path, plant_id: str) -> tuple[int, float, dict]:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    t0 = time.perf_counter()
    r = client.post("/api/cv/predict", files={"image": (path.name, path.read_bytes(), media)},
                    data={"plant_id": plant_id})
    return r.status_code, (time.perf_counter() - t0) * 1000, r.json()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--plant-id", default="pot1")
    parser.add_argument("--count", type=int, default=20, help="image uploads")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between cycles")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--concurrency", type=int, default=1, help=">1: parallel uploads (load test)")
    parser.add_argument("--no-sensors", action="store_true")
    parser.add_argument("--soil-start", type=float, default=45.0)
    parser.add_argument("--device-threshold", type=float, default=30.0, help="mock firmware's own dry threshold")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    paths = image_paths(args.split, args.images_dir)
    if not paths:
        print("ERROR: no images found", file=sys.stderr)
        return 2
    random.Random(args.seed).shuffle(paths)
    cycle: Iterator[Path] = itertools.cycle(paths)
    key = os.environ.get("SMARTAGRI_API_KEY")
    headers = {"X-API-Key": key} if key else {}
    soil = SoilSim(args.soil_start, args.device_threshold, args.seed)
    rng = random.Random(args.seed + 1)
    latencies: list[float] = []
    codes: dict[int, int] = {}
    t_start = time.perf_counter()

    with httpx.Client(base_url=args.url, headers=headers, timeout=30.0) as client:
        if args.concurrency > 1:
            batch = [next(cycle) for _ in range(args.count)]
            with ThreadPoolExecutor(args.concurrency) as pool:
                for code, ms, _ in pool.map(lambda p: post_image(client, p, args.plant_id), batch):
                    latencies.append(ms)
                    codes[code] = codes.get(code, 0) + 1
        else:
            for i in range(args.count):
                if not args.no_sensors:
                    reading = {"plant_id": args.plant_id, "soil_moisture_pct": soil.step(),
                               "temperature_c": round(rng.uniform(24, 31), 1), "humidity_pct": round(rng.uniform(55, 80), 1)}
                    client.post("/api/sensors", json=reading).raise_for_status()
                code, ms, body = post_image(client, next(cycle), args.plant_id)
                latencies.append(ms)
                codes[code] = codes.get(code, 0) + 1
                status = client.get(f"/api/plants/{args.plant_id}/status").json()
                cv = f"{body.get('class')} {body.get('confidence')}" if code == 200 else f"HTTP {code} {body.get('detail')}"
                print(f"[{i + 1:>3}] soil={status['sensor']['soil_moisture_pct'] if status['sensor'] else '-':>5} "
                      f"cv={cv:<22} alert={status['alert']['code']:<22} "
                      f"sensor_rule_water={status['irrigation']['watering_by_sensor_rule']}")
                time.sleep(args.interval)

    total = time.perf_counter() - t_start
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    print(f"uploads={len(latencies)} http_codes={codes} concurrency={args.concurrency} "
          f"predict_http_ms median={statistics.median(latencies):.1f} p95={p95:.1f} max={latencies[-1]:.1f} "
          f"throughput={len(latencies) / total:.1f}/s"
          + ("" if args.no_sensors or args.concurrency > 1 else f" device_local_waterings={soil.local_waterings}"))
    return 0 if set(codes) == {200} else 1


if __name__ == "__main__":
    sys.exit(main())
