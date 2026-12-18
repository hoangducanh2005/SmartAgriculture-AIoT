"""Thread-safe in-memory state: latest sensor readings, CV predictions and last image per plant.

The MVP has no database, so history is bounded and lost on restart (docs/PRD.md §4: history is
kept only if the infrastructure supports it).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

from backend.iot_rules import SensorReading


class TooManyPlants(ValueError):
    pass


class Store:
    def __init__(self, max_plants: int, predictions_kept: int, readings_kept: int) -> None:
        self._lock = threading.Lock()
        self.max_plants = max_plants
        self._readings: deque[SensorReading] = deque(maxlen=readings_kept)
        self._predictions: deque[dict[str, Any]] = deque(maxlen=predictions_kept)
        self._latest_reading: dict[str, SensorReading] = {}
        self._latest_prediction: dict[str, dict[str, Any]] = {}
        self._latest_image: dict[str, tuple[bytes, str]] = {}

    def _check_plant(self, plant_id: str) -> None:
        known = set(self._latest_reading) | set(self._latest_prediction)
        if plant_id not in known and len(known) >= self.max_plants:
            raise TooManyPlants(f"more than {self.max_plants} plant ids")

    def add_reading(self, r: SensorReading) -> None:
        with self._lock:
            self._check_plant(r.plant_id)
            self._readings.append(r)
            self._latest_reading[r.plant_id] = r

    def add_prediction(self, record: dict[str, Any], image: bytes | None = None, media_type: str = "") -> None:
        with self._lock:
            plant_id = record.get("plant_id")
            if plant_id:
                self._check_plant(plant_id)
                self._latest_prediction[plant_id] = record
                if image is not None:
                    self._latest_image[plant_id] = (image, media_type)
            self._predictions.append(record)

    def latest_reading(self, plant_id: str) -> SensorReading | None:
        with self._lock:
            return self._latest_reading.get(plant_id)

    def latest_prediction(self, plant_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._latest_prediction.get(plant_id)

    def latest_image(self, plant_id: str) -> tuple[bytes, str] | None:
        with self._lock:
            return self._latest_image.get(plant_id)

    def predictions(self, plant_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = [p for p in self._predictions if plant_id is None or p.get("plant_id") == plant_id]
        return items[-limit:][::-1]  # newest first

    def readings(self, plant_id: str, limit: int = 50) -> list[SensorReading]:
        with self._lock:
            items = [r for r in self._readings if r.plant_id == plant_id]
        return items[-limit:][::-1]

    def plants(self) -> list[str]:
        with self._lock:
            return sorted(set(self._latest_reading) | set(self._latest_prediction))
