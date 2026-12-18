"""IoT decision rules of docs/PRD.md §4 as pure functions.

* ``irrigation_advice`` depends on soil-moisture data only: it takes no CV input, so a CV result
  can never start or extend watering. The server sends no pump command at all; it reports what
  the sensor rule says, and the device keeps its own threshold, timeout, cooldown and fail-safe.
* ``cv_alert`` combines the latest CV result with the soil state into an alert. "stressed" is a
  visual symptom, not a diagnosis of water shortage, and messages say so.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SensorReading:
    plant_id: str
    soil_moisture_pct: float
    temperature_c: float | None
    humidity_pct: float | None
    received_at: dt.datetime  # server clock (device clocks are not trusted)


def age_s(then: dt.datetime, now: dt.datetime) -> float:
    return (now - then).total_seconds()


def soil_state(reading: SensorReading | None, now: dt.datetime, soil_cfg: dict[str, Any]) -> str:
    """``dry`` / ``ok`` / ``unknown`` (no reading, or older than ``sensor_max_age_s``)."""
    if reading is None or age_s(reading.received_at, now) > float(soil_cfg["sensor_max_age_s"]):
        return "unknown"
    return "dry" if reading.soil_moisture_pct < float(soil_cfg["dry_below_pct"]) else "ok"


def irrigation_advice(reading: SensorReading | None, now: dt.datetime, soil_cfg: dict[str, Any]) -> dict[str, Any]:
    """What the soil-moisture rule says. Deliberately has no CV parameter."""
    state = soil_state(reading, now, soil_cfg)
    messages = {
        "dry": (True, "Độ ẩm đất dưới ngưỡng: tưới theo ngưỡng cảm biến và interlock của thiết bị."),
        "ok": (False, "Độ ẩm đất đủ: không cần tưới."),
        "unknown": (False, "Không có dữ liệu cảm biến mới: server không đề xuất tưới; thiết bị giữ fail-safe cục bộ."),
    }
    water, message = messages[state]
    return {"soil_state": state, "watering_by_sensor_rule": water, "message": message,
            "dry_below_pct": float(soil_cfg["dry_below_pct"])}


def fresh_cv(cv: dict[str, Any] | None, now: dt.datetime, cv_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The prediction if it is recent enough to be used for alerts, else ``None``."""
    if cv is None:
        return None
    ts = dt.datetime.fromisoformat(cv["timestamp"])
    return cv if age_s(ts, now) <= float(cv_cfg["max_age_s"]) else None


def cv_alert(cv: dict[str, Any] | None, soil: str) -> dict[str, str]:
    """Alert for one plant from the (fresh) CV result and the soil state — PRD §4 table."""
    def alert(level: str, code: str, message: str) -> dict[str, str]:
        return {"level": level, "code": code, "message": message}

    if cv is None:
        return alert("info", "no_recent_cv", "Chưa có kết quả CV gần đây; tưới vẫn theo cảm biến.")
    if cv["status"] != "ok":
        return alert("info", "cv_uncertain",
                     "CV không kết luận (confidence dưới ngưỡng); tưới vẫn theo cảm biến.")
    if cv["class"] == "stressed":
        return {
            "dry": alert("warning", "stress_dry_soil",
                         "Cây có biểu hiện stress và đất khô; tưới theo quy tắc cảm biến."),
            "ok": alert("warning", "stress_check_cause",
                        "Cây có biểu hiện stress dù độ ẩm đất bình thường/cao: kiểm tra nguyên nhân khác "
                        "(stress không đồng nghĩa thiếu nước); không tưới thêm do AI."),
            "unknown": alert("warning", "stress_sensor_unknown",
                             "Cây có biểu hiện stress nhưng cảm biến đất không có dữ liệu mới: kiểm tra cây và "
                             "cảm biến; không tự tưới dựa trên CV."),
        }[soil]
    return {
        "dry": alert("info", "dry_soil", "Đất khô; tưới theo ngưỡng cảm biến và interlock của thiết bị."),
        "ok": alert("none", "ok", "Tiếp tục theo dõi."),
        "unknown": alert("info", "sensor_unknown",
                         "Cảm biến đất không có dữ liệu mới; không tự tưới dựa trên CV."),
    }[soil]
