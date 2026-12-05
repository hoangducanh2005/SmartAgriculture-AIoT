# API Contracts — v1 draft

Version 0.1 | All examples are synthetic; not live endpoints.

## 1. Common conventions

REST base `/api/v1`; JSON UTF-8 except image upload. Timestamps ISO 8601 UTC (e.g. 2026-12-05T04:00:00Z); IDs UUID strings unless noted. Zone_id/device_id are UUIDs issued by registry; device credentials determine allowed zone; body identifiers must match. Device-generated event/image/command IDs remain stable across retry. Units: soil moisture relative calibrated percent [0,100], air humidity %RH [0,100], temperature °C, duration seconds; no fabricated 0 for unknown. User endpoints Bearer token (viewer/operator scoped zones); camera device token; broker per-device credentials and ACL. All queries verify access. Responses `{"data": ..., "request_id": "..."}`; errors `{"error":{"code":"...","message":"...","details":{}},"request_id":"..."}`. HTTP 400 invalid, 401 auth, 403 scope, 404 missing, 409 conflict, 413 too large, 422 schema/semantic invalid, 429 rate limit, 503 unavailable. List pagination limit default 50 max 200, cursor opaque and stable; response data `{"items":[],"next_cursor":null}`. `from` inclusive, `to` exclusive UTC. No HTTP success implies physical action success.

## 2. REST endpoints

| Method | Path | Purpose | Access |
|---|---|---|---|
| GET | /health | Liveness without sensitive details | Internal |
| GET | /api/v1/zones | List assigned zones | Viewer+ |
| GET | /api/v1/zones/{zone_id}/status | Latest sensor, image/inference, device state, stale flags | Viewer+ |
| GET | /api/v1/zones/{zone_id}/telemetry | History with from/to/cursor | Viewer+ |
| GET | /api/v1/zones/{zone_id}/images | History with from/to/cursor | Viewer+ |
| POST | /api/v1/images | Upload capture, enqueue inference | Camera |
| GET | /api/v1/images/{image_id} | Metadata and job/result summary | Viewer+ |
| GET | /api/v1/images/{image_id}/content | Original JPEG (authorized) | Viewer+ |
| GET | /api/v1/images/{image_id}/detections | Primary result including bbox | Viewer+ |
| GET | /api/v1/zones/{zone_id}/alerts | Alert history | Viewer+ |
| PATCH | /api/v1/alerts/{alert_id} | Acknowledge alert, body {acknowledged:true} | Operator |
| POST | /api/v1/zones/{zone_id}/commands | Request START/STOP/SET_MODE | Operator |
| GET | /api/v1/commands/{command_id} | Command status and timestamps | Viewer+ |
| GET | /api/v1/zones/{zone_id}/irrigation | Irrigation event history | Viewer+ |
| GET | /api/v1/zones/{zone_id}/config | Desired and applied config | Viewer+ |
| PUT | /api/v1/zones/{zone_id}/config | Update config with version check | Operator |

Auth issuance and registry provisioning are admin deployment tasks for MVP; don't create public registration. Status returns `telemetry`, `image`, `inference`, `controller_state` (nullable), `telemetry_stale`, `image_stale`, `controller_online`, `camera_online`, `desired_config_version`, `applied_config_version`. Online means recent heartbeat, not proven network connectivity; default controller timeout 90s, camera 45min. State uses server time and validated device timestamps; stale flags remain true if missing.

### 2.1 Upload

Multipart fields: `image_id`, `device_id`, `zone_id`, `captured_at`, `file` (image/jpeg). Initial 2 MiB limit configurable; validate content by decode, not only extension, width/height limit 4096 each and bounded total pixels. Untrusted names never used for storage paths. Capture timestamp must have synchronized clock; reject invalid timestamps (future skew >60s) or explicitly quarantine, no fusion on untrusted timestamps. 202 with `data:{image_id,job_id,status:"queued"}`; identical retry returns existing image/job (200 or 202 depending state). Same ID different bytes/metadata → 409. Rate-limit per device. Client retries transient 429/5xx/network with exponential backoff and jitter, max 3 attempts; no retry on permanent 4xx. Image status stays separate from job status.

### 2.2 Detection result example

```json
{
  "data": {
    "image_id": "00000000-0000-4000-8000-000000000001",
    "model_version": "example-model-v1",
    "inference_config_version": "example-config-v1",
    "outcome": "ok",
    "image_width": 640,
    "image_height": 480,
    "latency_ms": 120,
    "detections": [
      {"class_id": 1, "class_name": "early_blight", "score": 0.91, "bbox_xyxy": [100, 80, 240, 210]}
    ]
  },
  "request_id": "example"
}
```

Class ID is illustrative, actual mapping from model metadata; bbox pixel coordinates in original image, min inclusive/max exclusive. `outcome`: ok (nonempty), no_detections (empty), unusable (empty + reason), failed (empty + error). Pending/processing job yields 202 and job state instead of prediction. Failed outcome never represented as healthy.

### 2.3 Command lifecycle

POST body example: `{"command_id":"00000000-0000-4000-8000-000000000002","type":"START","duration_s":3}`. START requires duration 1..configured max; STOP has no duration; SET_MODE accepts `mode:"AUTO"|"OFF"` only. MANUAL is entered via START; after completion controller remains MANUAL with pump OFF until SET_MODE or STOP. STOP sets OFF and overrides pending/running START. API sets expiry (default 15s for START/SET_MODE, 30s STOP), target controller and config version. Return 202 accepted, not executed. Repeated same command_id/payload by same authorized user returns prior status; mismatched payload → 409. START rejected if stale/invalid telemetry, offline, pending/running START, mismatch applied config, or safety limits; STOP still accepted for publish attempt when offline, but cannot guarantee delivery. Device rejects expired commands and uses local monotonic timer. Never auto-reissue START after unknown delivery; operator checks actual state.

States: accepted → published → acknowledged → running → succeeded/failed; rejected, expired and unknown allowed. ACK rejected maps rejected; terminal device result can advance directly from earlier state if messages arrive out of order. Expired means known never executed (device rejection or never published); unknown for possible execution without result. Late authenticated result can reconcile unknown; don't overwrite terminal verified result with delayed ACK. STOP success means device reports output OFF, not verified water flow. State transitions and provenance logged.

### 2.4 Config

PUT body includes `expected_version` + new config fields per DATA-SCHEMA; server validates all fields and increments version. HTTP 409 on stale expected version. Publish retained desired config; device validates and ACKs applied/rejected. Device cannot start irrigation on stale/mismatched config from manual command; local AUTO uses last safe applied config until new config accepted, except latched fault or OFF. Config changes don't implicitly enable AUTO. API distinguishes desired/applied versions; if invalid new settings, expose rejection and keep last safe applied version.

## 3. MQTT contract

Prefix `smartagri/v1/devices/{device_id}/` for controller; camera may use HTTP only, online based on uploads. UTF-8 JSON, QoS 1; no exactly-once assumption. Each message includes `schema_version:1` and `device_id`. Broker ACL: device publishes only own telemetry/state/ack/result/irrigation/config_ack and subscribes own command/config; backend appropriate reverse permissions. TLS when not isolated lab. Last will offline retained state indicator with server receipt timestamp; status heartbeat reconciles it. Never retain command messages.

| Topic suffix | Direction | Retained | Additional fields |
|---|---|---|---|
| telemetry | Device → backend | No | event_id, zone_id, observed_at, soil_moisture_pct, air_temp_c, air_humidity_pct, validity (per field boolean), clock_synced |
| state | Device → backend | Yes | event_id, zone_id, observed_at, mode, pump_on, fault_code (nullable), applied_config_version, online, clock_synced |
| command | Backend → device | No | command_id, zone_id, type, duration_s or mode, issued_at, expires_at, config_version |
| ack | Device → backend | No | command_id, zone_id, observed_at, status (accepted/rejected), reason_code (nullable) |
| result | Device → backend | No | command_id, zone_id, observed_at, status (succeeded/failed), reason_code, pump_on, runtime_s (nullable) |
| irrigation | Device → backend | No | event_id, zone_id, command_id (nullable for auto), started_at, ended_at, runtime_s, trigger (auto/manual), stop_reason, clock_synced |
| config | Backend → device | Yes | zone_id, config_version, config (object) |
| config_ack | Device → backend | No | zone_id, observed_at, config_version, status (applied/rejected), reason_code |

Telemetry example:

```json
{"schema_version":1,"device_id":"00000000-0000-4000-8000-000000000003","event_id":"00000000-0000-4000-8000-000000000004","zone_id":"00000000-0000-4000-8000-000000000005","observed_at":"2026-12-05T04:00:00Z","soil_moisture_pct":27.4,"air_temp_c":29.2,"air_humidity_pct":76.0,"validity":{"soil_moisture_pct":true,"air_temp_c":true,"air_humidity_pct":true},"clock_synced":true}
```

If invalid field use null + validity false. Unsynced observed_at may be null; backend stores received_at but excludes from time-based fusion. Reject expired START/SET_MODE if clock unsynced; local STOP is always possible, remote STOP accepted only when authenticated and targeted (safe to stop even if clock unreliable). MQTT redelivery dedupe via event_id (commands by command_id, ACK/result idempotent). Device remembers recent commands durably or blocks new starts after reset until reconciliation. Retry telemetry/irrigation with bounded queue; report drops, no claim guaranteed delivery. For manual commands backend tracks ACK and result; use durable outbox for publish retries of same ID only until expiry. A STOP must not be held behind a long START queue.

## 4. Error codes and tests

`INVALID_PAYLOAD`, `DEVICE_OFFLINE`, `SENSOR_INVALID`, `SENSOR_STALE`, `CONFIG_MISMATCH`, `SAFETY_INTERLOCK`, `COMMAND_CONFLICT`, `COMMAND_EXPIRED`, `PUMP_TIMEOUT`, `RATE_LIMITED`, `IMAGE_INVALID`, `IMAGE_TOO_LARGE`, `MODEL_UNAVAILABLE`, `INFERENCE_FAILED`, `INSUFFICIENT_EVIDENCE`, `FORBIDDEN`. Test cross-zone access, malformed payload, duplicate/out-of-order MQTT, expired command, offline STOP, upload duplicates, worker failure, sensor invalid/stale, no detections. Generate OpenAPI from FastAPI when implementing; schema changes require doc/changelog update and compatibility review.
