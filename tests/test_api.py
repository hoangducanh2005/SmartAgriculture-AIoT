"""Tests for P4: Predictor, IoT rules, FastAPI endpoints.

SYNTHETIC images and a random-init checkpoint (no dataset, no GPU); one optional test checks the
real checkpoint against the P3 predictions when those local files exist.
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import io
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import iot_rules
from backend.app import create_app
from src.cv.config import REPO_ROOT, load_config, repo_path
from src.cv.model import build_model, save_checkpoint
from src.cv.predict import ImageRejected, Predictor, validate_roi

CFG = load_config()
API_KEYS = {"status", "class", "confidence", "probabilities", "latency_ms", "model_version", "threshold", "roi",
            "plant_id", "timestamp"}


def encode(arr: np.ndarray, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def noise(w: int = 160, h: int = 120, seed: int = 0) -> np.ndarray:
    """SYNTHETIC leafy-ish noise image."""
    return np.random.default_rng(seed).integers(20, 220, (h, w, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    save_checkpoint(path, build_model(2, None), {"classes": ["healthy", "stressed"],
                                                 "preprocess": CFG["preprocess"], "model_version": "test-v0"})
    return path


def predictor(ckpt: Path, **overrides) -> Predictor:
    inf = copy.deepcopy(CFG["inference"])
    inf.update(overrides)
    return Predictor(ckpt, inf, "cpu")


def client(p: Predictor, api_key: str = "") -> TestClient:
    return TestClient(create_app(predictor=p, api_key=api_key))


def upload(c: TestClient, data: bytes, plant_id: str | None = "pot1", ctype: str = "image/jpeg", **kw):
    form = {"plant_id": plant_id} if plant_id is not None else {}
    return c.post("/api/cv/predict", files={"image": ("x", data, ctype)}, data=form, **kw)


# ----------------------------------------------------------------------------- predict endpoint


def test_predict_ok_is_stored_and_served(ckpt: Path) -> None:
    data = encode(noise())
    with client(predictor(ckpt, confidence_threshold=0.0)) as c:
        r = upload(c, data)
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) == API_KEYS and list(body)[:2] == ["status", "class"]
        assert body["status"] == "ok" and body["class"] in ("healthy", "stressed")
        assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
        assert body["model_version"] == "test-v0" and body["plant_id"] == "pot1"
        assert c.get("/api/cv/history", params={"plant_id": "pot1"}).json()[0] == body
        img = c.get("/api/cv/image/pot1")
        assert img.content == data and img.headers["content-type"] == "image/jpeg"
        assert upload(c, encode(noise(seed=1), "PNG"), ctype="image/png").status_code == 200


def test_low_confidence_returns_unknown_with_probabilities(ckpt: Path) -> None:
    with client(predictor(ckpt, confidence_threshold=1.01)) as c:
        body = upload(c, encode(noise())).json()
    assert body["status"] == "uncertain" and body["class"] == "unknown" and len(body["probabilities"]) == 2


def truncated_jpeg() -> bytes:
    data = encode(noise())
    return data[: len(data) // 2]


@pytest.mark.parametrize("data,ctype,code", [
    (b"", "image/jpeg", 400),
    (b"not an image at all", "image/jpeg", 415),
    (encode(noise(), "GIF"), "image/jpeg", 415),            # format is sniffed, header not trusted
    (encode(noise()), "text/plain", 415),
    (truncated_jpeg(), "image/jpeg", 400),
    (encode(np.zeros((120, 160, 3), np.uint8)), "image/jpeg", 400),        # black / covered lens
    (encode(np.full((120, 160, 3), 128, np.uint8)), "image/jpeg", 400),    # uniform
    (encode(noise(32, 32)), "image/jpeg", 400),                            # ROI too small
])
def test_bad_images_are_rejected_without_prediction(ckpt: Path, data: bytes, ctype: str, code: int) -> None:
    with client(predictor(ckpt)) as c:
        r = upload(c, data, ctype=ctype)
        assert r.status_code == code, r.text
        assert "class" not in r.json() and c.get("/api/cv/history").json() == []


def test_missing_image_bad_plant_id_and_size_limit(ckpt: Path) -> None:
    with client(predictor(ckpt, max_upload_bytes=2000)) as c:
        assert c.post("/api/cv/predict", data={"plant_id": "pot1"}).status_code == 400
        assert upload(c, encode(noise()), plant_id="../etc").status_code == 400
        assert upload(c, encode(noise(400, 300))).status_code == 413


def test_api_key_required_when_configured(ckpt: Path) -> None:
    with client(predictor(ckpt), api_key="s3cret") as c:
        assert upload(c, encode(noise())).status_code == 401
        assert upload(c, encode(noise()), headers={"X-API-Key": "wrong"}).status_code == 401
        assert upload(c, encode(noise()), headers={"X-API-Key": "s3cret"}).status_code == 200
        reading = {"plant_id": "pot1", "soil_moisture_pct": 40}
        assert c.post("/api/sensors", json=reading).status_code == 401
        assert c.post("/api/sensors", json=reading, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/health").json()["api_key_required"] is True


# ----------------------------------------------------------------------------- sensors / status / safety


@pytest.mark.parametrize("payload", [
    {"plant_id": "pot1", "soil_moisture_pct": 120},
    {"plant_id": "pot1", "soil_moisture_pct": 40, "temperature_c": 99},
    {"plant_id": "pot 1", "soil_moisture_pct": 40},
    {"plant_id": "pot1", "soil_moisture_pct": 40, "pump": "on"},   # unknown fields refused
    {"plant_id": "pot1"},
])
def test_invalid_sensor_payloads(ckpt: Path, payload: dict) -> None:
    with client(predictor(ckpt)) as c:
        assert c.post("/api/sensors", json=payload).status_code == 422


def test_status_irrigation_ignores_cv_results(ckpt: Path) -> None:
    """Same soil reading -> same irrigation block, whatever the CV says; only the alert changes."""
    with client(predictor(ckpt, confidence_threshold=0.0)) as c:
        assert c.get("/api/plants/pot1/status").status_code == 404
        c.post("/api/sensors", json={"plant_id": "pot1", "soil_moisture_pct": 20, "temperature_c": 28})
        before = c.get("/api/plants/pot1/status").json()
        assert before["alert"]["code"] == "no_recent_cv" and before["irrigation"]["soil_state"] == "dry"
        for seed in range(4):
            upload(c, encode(noise(seed=seed)))
            after = c.get("/api/plants/pot1/status").json()
            assert after["irrigation"] == before["irrigation"]
            assert after["alert"]["code"] in {"stress_dry_soil", "dry_soil"}
        assert c.get("/api/plants").json() == ["pot1"]


def test_cv_code_has_no_actuator_path() -> None:
    """CV module never references pumps/relays/irrigation; the API exposes no pump route."""
    pattern = re.compile(r"pump|relay|irrigat|actuat", re.IGNORECASE)
    hits = [p.name for p in (REPO_ROOT / "src" / "cv").glob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert hits == []
    app = create_app(predictor=object(), api_key="")  # routes only; predictor unused
    assert not [r.path for r in app.routes if "pump" in getattr(r, "path", "")]


# ----------------------------------------------------------------------------- pure rules


NOW = dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone.utc)
SOIL = {"dry_below_pct": 30, "sensor_max_age_s": 600}


def reading(pct: float, age: float = 0) -> iot_rules.SensorReading:
    return iot_rules.SensorReading("p", pct, 25.0, 60.0, NOW - dt.timedelta(seconds=age))


@pytest.mark.parametrize("cv,soil,code,level", [
    ({"status": "ok", "class": "healthy"}, "dry", "dry_soil", "info"),
    ({"status": "ok", "class": "stressed"}, "dry", "stress_dry_soil", "warning"),
    ({"status": "ok", "class": "stressed"}, "ok", "stress_check_cause", "warning"),
    ({"status": "ok", "class": "healthy"}, "ok", "ok", "none"),
    ({"status": "uncertain", "class": "unknown"}, "dry", "cv_uncertain", "info"),
    ({"status": "ok", "class": "stressed"}, "unknown", "stress_sensor_unknown", "warning"),
    (None, "ok", "no_recent_cv", "info"),
])
def test_prd_decision_table(cv: dict | None, soil: str, code: str, level: str) -> None:
    a = iot_rules.cv_alert(cv, soil)
    assert (a["code"], a["level"]) == (code, level)
    assert "thiếu nước" not in a["message"] or "không đồng nghĩa" in a["message"]


def test_soil_rules_and_staleness() -> None:
    assert iot_rules.irrigation_advice(reading(20), NOW, SOIL)["watering_by_sensor_rule"] is True
    assert iot_rules.irrigation_advice(reading(45), NOW, SOIL)["watering_by_sensor_rule"] is False
    stale = iot_rules.irrigation_advice(reading(5, age=601), NOW, SOIL)
    assert stale["soil_state"] == "unknown" and stale["watering_by_sensor_rule"] is False
    assert iot_rules.irrigation_advice(None, NOW, SOIL)["soil_state"] == "unknown"
    old_cv = {"status": "ok", "class": "stressed", "timestamp": (NOW - dt.timedelta(hours=2)).isoformat()}
    assert iot_rules.fresh_cv(old_cv, NOW, {"max_age_s": 3600}) is None


# ----------------------------------------------------------------------------- predictor details


def test_per_plant_roi_and_invalid_roi(ckpt: Path) -> None:
    p = predictor(ckpt, rois={"pot2": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0}})
    assert p.roi_for("pot2") == {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0} and p.roi_for("pot1")["w"] == 1.0
    with pytest.raises(ImageRejected, match="too small"):  # 80 px wide image -> 40 px ROI
        p.predict_bytes(encode(noise(80, 120)), "pot2")
    for bad in ({"x": 0.8, "y": 0, "w": 0.5, "h": 1}, {"x": 0, "y": 0, "w": 0, "h": 1}, {"x": 0}):
        with pytest.raises(ValueError):
            validate_roi(bad)


def test_real_checkpoint_matches_p3_predictions() -> None:
    """API path (bytes -> Predictor) gives the same class as P3 evaluate for confident test images."""
    preds = REPO_ROOT / "reports" / "cv" / "evaluation" / "predictions_test.csv"
    ckpt = repo_path(CFG["model"]["artifacts_dir"]) / "best.pt"
    manifest = repo_path(CFG["dataset"]["manifest"])
    if not (preds.is_file() and ckpt.is_file() and manifest.is_file()):
        pytest.skip("real checkpoint / P3 predictions not available")
    paths = {r["image_id"]: repo_path(r["path"]) for r in csv.DictReader(open(manifest)) if r["split"] == "test"}
    rows = [r for r in csv.DictReader(open(preds)) if float(r["confidence"]) >= 0.8][:20]
    if not all(paths[r["image_id"]].is_file() for r in rows):
        pytest.skip("processed images not available")
    p = Predictor.from_config(CFG, "cpu")
    for r in rows:
        assert p.predict_bytes(paths[r["image_id"]].read_bytes()).label == r["pred"], r["image_id"]
