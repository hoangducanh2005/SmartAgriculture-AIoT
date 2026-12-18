"""FastAPI backend: CV inference endpoint, sensor ingest, per-plant status/alerts and the dashboard.

Endpoints (contract: docs/API.md):
  GET  /                                 dashboard (frontend/index.html)
  GET  /api/health
  POST /api/cv/predict                   multipart: image (JPEG/PNG), plant_id (optional)
  GET  /api/cv/history?plant_id=&limit=
  GET  /api/cv/image/{plant_id}          last image analysed for the plant
  POST /api/sensors                      JSON sensor reading from the ESP32
  GET  /api/plants
  GET  /api/plants/{plant_id}/status     sensor + irrigation (sensor rule only) + CV + alert

The CV result only feeds alerts. There is no pump endpoint: watering stays with the device's
threshold logic and fail-safes (docs/PRD.md §4). If the env var SMARTAGRI_API_KEY is set, every
POST needs the header ``X-API-Key``.

Run:
    .venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import datetime as dt
import hmac
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.iot_rules import SensorReading, age_s, cv_alert, fresh_cv, irrigation_advice, soil_state
from backend.store import Store, TooManyPlants
from src.cv.config import DEFAULT_CONFIG, REPO_ROOT, load_config
from src.cv.predict import ImageRejected, Predictor

IOT_CONFIG = REPO_ROOT / "configs" / "iot.yaml"
DASHBOARD = REPO_ROOT / "frontend" / "index.html"
PLANT_ID_RE = r"^[A-Za-z0-9_-]{1,32}$"
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MEDIA_TYPES = {b"\xff\xd8": "image/jpeg", b"\x89P": "image/png"}


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.isoformat(timespec="seconds")


class SensorIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plant_id: str = Field(pattern=PLANT_ID_RE)
    soil_moisture_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    temperature_c: float | None = Field(default=None, ge=-20, le=60, allow_inf_nan=False)
    humidity_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)


def check_plant_id(plant_id: str | None) -> None:
    if plant_id is not None and not re.fullmatch(PLANT_ID_RE, plant_id):
        raise HTTPException(400, "plant_id must match [A-Za-z0-9_-]{1,32}")


def reading_json(r: SensorReading | None, now: dt.datetime) -> dict[str, Any] | None:
    if r is None:
        return None
    return {"soil_moisture_pct": r.soil_moisture_pct, "temperature_c": r.temperature_c,
            "humidity_pct": r.humidity_pct, "received_at": iso(r.received_at),
            "age_s": round(age_s(r.received_at, now), 1)}


def create_app(cv_config: Path = DEFAULT_CONFIG, iot_config: Path = IOT_CONFIG,
               predictor: Predictor | None = None, api_key: str | None = None) -> FastAPI:
    cfg = load_config(cv_config)
    iot = yaml.safe_load(Path(iot_config).read_text(encoding="utf-8"))
    key = (api_key if api_key is not None else os.environ.get("SMARTAGRI_API_KEY")) or None  # "" = no auth
    lim = iot["limits"]
    store = Store(int(lim["max_plants"]), int(lim["predictions_kept"]), int(lim["readings_kept"]))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = predictor or Predictor.from_config(cfg)  # model loaded once
        yield

    app = FastAPI(title="SmartAgriculture AIoT", version="0.4.0", lifespan=lifespan)
    app.state.store = store

    def require_key(request: Request) -> None:
        if key is not None and not hmac.compare_digest(request.headers.get("x-api-key", ""), key):
            raise HTTPException(401, "missing or wrong X-API-Key")

    @app.middleware("http")
    async def reject_large_uploads(request: Request, call_next):  # before the multipart body is parsed
        length = request.headers.get("content-length")
        max_bytes = app.state.predictor.max_upload_bytes
        if request.url.path == "/api/cv/predict" and length and length.isdigit() and int(length) > max_bytes + 65536:
            return JSONResponse({"detail": f"upload larger than {max_bytes} bytes"}, status_code=413)
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD, media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        p: Predictor = app.state.predictor
        return {"status": "ok", "model_version": p.model_version, "device": str(p.device),
                "confidence_threshold": p.threshold, "classes": p.classes, "api_key_required": key is not None}

    @app.post("/api/cv/predict")
    async def predict(request: Request, image: UploadFile | None = File(None),
                      plant_id: str | None = Form(None)) -> dict[str, Any]:
        require_key(request)
        plant_id = plant_id or None
        check_plant_id(plant_id)
        if image is None:
            raise HTTPException(400, "missing multipart field 'image'")
        if (image.content_type or "").lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(415, f"content type {image.content_type!r} not supported; send image/jpeg or image/png")
        max_bytes = app.state.predictor.max_upload_bytes
        data = await image.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"upload larger than {max_bytes} bytes")
        try:
            pred = await run_in_threadpool(app.state.predictor.predict_bytes, data, plant_id)
        except ImageRejected as exc:
            raise HTTPException(exc.status_code, exc.reason) from exc
        record = {**pred.to_api(), "plant_id": plant_id, "timestamp": iso(utcnow())}
        try:
            store.add_prediction(record, data, MEDIA_TYPES.get(data[:2], "application/octet-stream"))
        except TooManyPlants as exc:
            raise HTTPException(400, str(exc)) from exc
        return record

    @app.get("/api/cv/history")
    def history(plant_id: str | None = None, limit: int = Query(20, ge=1, le=200)) -> list[dict[str, Any]]:
        check_plant_id(plant_id)
        return store.predictions(plant_id, limit)

    @app.get("/api/cv/image/{plant_id}")
    def last_image(plant_id: str) -> Response:
        check_plant_id(plant_id)
        item = store.latest_image(plant_id)
        if item is None:
            raise HTTPException(404, "no image for this plant")
        data, media_type = item
        return Response(data, media_type=media_type,
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.post("/api/sensors")
    def sensors(reading: SensorIn, request: Request) -> dict[str, Any]:
        require_key(request)
        r = SensorReading(reading.plant_id, reading.soil_moisture_pct, reading.temperature_c,
                          reading.humidity_pct, utcnow())
        try:
            store.add_reading(r)
        except TooManyPlants as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"status": "ok", "plant_id": r.plant_id, "received_at": iso(r.received_at),
                "soil_state": soil_state(r, r.received_at, iot["soil"])}

    @app.get("/api/plants")
    def plants() -> list[str]:
        return store.plants()

    @app.get("/api/plants/{plant_id}/status")
    def plant_status(plant_id: str) -> dict[str, Any]:
        check_plant_id(plant_id)
        now = utcnow()
        reading, cv = store.latest_reading(plant_id), store.latest_prediction(plant_id)
        if reading is None and cv is None:
            raise HTTPException(404, "unknown plant_id")
        irrigation = irrigation_advice(reading, now, iot["soil"])  # sensor data only, never CV
        recent_cv = fresh_cv(cv, now, iot["cv"])
        return {"plant_id": plant_id, "generated_at": iso(now), "sensor": reading_json(reading, now),
                "irrigation": irrigation, "cv": cv, "cv_used_for_alert": recent_cv is not None,
                "alert": cv_alert(recent_cv, irrigation["soil_state"])}

    return app


app = create_app()  # reads configs only; the model is loaded once at startup (lifespan)
