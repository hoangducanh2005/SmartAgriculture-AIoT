"""Tests for backend/iot_rules.py (PRD §4 decision table). Pure functions: no torch, runs on the Pi."""

from __future__ import annotations

import datetime as dt

import pytest

from backend import iot_rules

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
