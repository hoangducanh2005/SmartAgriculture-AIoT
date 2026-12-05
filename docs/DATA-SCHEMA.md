# Data Schema — PostgreSQL / Image Storage

Version 0.1 | Logical schema draft; migrations to be implemented P4.

## 1. Conventions

UUID PK for entities, timestamptz UTC; `created_at` server generated, device `observed_at` can be nullable if unsynced. FK restrict by default; no automatic destructive cascading without retention review. Use numeric or double precision for sensor scores, finite/range validation in API and DB. All zone/device cross-references enforce matching ownership (composite FK or transactional service validation). Payloads use snake_case. Store nullable fields explicitly, never fill missing readings with 0. Historical records append-only except state/status updates and alert ack. Maintain audit trail for commands/config changes.

## 2. Entities

| Table | Essential fields and constraints |
|---|---|
| users | id UUID PK, username unique, password_hash, active bool, created_at |
| zones | id UUID PK, name text, crop text default tomato, created_at |
| zone_memberships | user_id FK, zone_id FK, role viewer/operator, PK(user_id,zone_id) |
| devices | id UUID PK, zone_id FK, kind controller/camera, name, active, credential_hash/reference, last_seen_at; one active controller per zone in MVP |
| zone_configs | zone_id FK, version int, config jsonb, created_by FK users, created_at; PK(zone_id,version), immutable snapshot |
| device_config_status | device_id PK/FK, applied_version nullable, last_ack_version nullable, ack_status, reason_code, updated_at |
| telemetry | id UUID PK (= event_id), zone_id/device_id FK, observed_at nullable, received_at, clock_synced bool, soil_moisture_pct nullable, air_temp_c nullable, air_humidity_pct nullable, validity jsonb; percent [0,100] |
| device_states | event_id UUID PK, device_id/zone_id FK, observed_at nullable, received_at, clock_synced, mode, pump_on bool, fault_code nullable, applied_config_version nullable, online bool |
| images | id UUID PK (= image_id), zone_id/device_id FK, captured_at, received_at, storage_key unique, sha256, content_type, size_bytes, width, height, created_at |
| models | version text PK, weights_sha256, dataset_version, class_map jsonb, framework_version, created_at |
| inference_configs | version text PK, config jsonb, created_at; immutable thresholds/imgsz/NMS settings |
| inference_jobs | id UUID PK, image_id FK, model_version FK, inference_config_version FK, status, attempts int, lease_until nullable, last_error nullable, created_at, updated_at; unique(image_id,model_version,inference_config_version) |
| inference_results | id UUID PK, job_id unique FK, outcome, latency_ms nullable, reason_code nullable, processed_at; image/model/config via job |
| detections | id UUID PK, result_id FK, class_id int, class_name text, score float [0,1], xmin/ymin/xmax/ymax float; positive area and within original image |
| assessments | id UUID PK, zone_id FK, result_id nullable FK, telemetry_id nullable FK, rule_id, rule_version, outcome, reasons jsonb, created_at; at least one evidence reference |
| alerts | id UUID PK, zone_id FK, rule_id, class_name nullable, severity info/warning, message, dedup_key, first_seen_at, last_seen_at, evidence_count, latest_assessment_id FK, acknowledged_at nullable, acknowledged_by nullable FK |
| commands | id UUID PK (= command_id), zone_id/device_id FK, requested_by FK, type START/STOP/SET_MODE, payload jsonb, config_version, status, issued_at, expires_at, ack_at nullable, result_at nullable, reason_code nullable, updated_at |
| command_events | id UUID PK, command_id FK, status, source, payload jsonb, received_at; dedup stable digest of message/event |
| command_outbox | command_id PK/FK, attempts, next_attempt_at, published_at nullable, last_error nullable |
| irrigation_events | id UUID PK (= event_id), zone_id/device_id FK, command_id nullable FK, trigger auto/manual, started_at nullable, ended_at nullable, runtime_s >=0, stop_reason, clock_synced, received_at |

`device_states` stores heartbeat snapshots; UI selects latest valid receipt/event, respects out-of-order timestamps and last will. Last will may be handled as a separate presence update on devices, with server receipt time; don't overwrite physical pump state from offline indicator. `inference_results.outcome` ok/no_detections/unusable/failed; jobs queued/processing/succeeded/failed; detections empty for non-ok. Class_map freezes ID to name per model. Command status accepted/published/acknowledged/running/succeeded/failed/rejected/expired/unknown. Irrigation runtime measures output ON duration; do not infer water volume. Alert dedup uses zone+rule+class and active time window, transactionally update rather than double count on duplicate assessment; unique evidence per rule/version/source combination (null-safe uniqueness or digest).

## 3. Zone configuration

Synthetic default values for lab tests (not agronomic recommendations):

```json
{
  "soil_low_pct": 30,
  "soil_high_pct": 45,
  "air_humidity_warning_pct": 80,
  "sensor_sample_s": 2,
  "consecutive_low_samples": 3,
  "telemetry_interval_s": 30,
  "capture_interval_s": 900,
  "local_sensor_max_age_s": 10,
  "telemetry_stale_s": 90,
  "image_stale_s": 2700,
  "max_pump_pulse_s": 5,
  "pump_cooldown_s": 120,
  "pump_budget_24h_s": 60,
  "soil_calibration": {"dry_raw": null, "wet_raw": null}
}
```

Validation: 0 ≤ low < high ≤ 100; humidity threshold in range; positive bounded timing values; local max age ≥ sample period; budget ≥ max pulse; dry/wet raw required and distinct before auto enable; firmware-specific ADC range verified on selected hardware. Use relative moisture from calibrated dry/wet endpoints, not volumetric water content. Boot config with null calibration must remain safe OFF. Device validates config independently. `mode` is runtime state, not desired config. Model confidence/class thresholds are stored in immutable inference_configs, not irrigation config. Backend recommendation engine version separately tracked in assessments.

## 4. Storage and indexing

Image key `images/{zone_uuid}/{YYYY}/{MM}/{image_uuid}.jpg`, generated server side; optional overlay regenerated from detections. Use atomic write then DB transaction and cleanup/reconciliation. No raw image path from user. Store sha256, dimensions and MIME. Serve via authorized API. Dataset files and weights separate from runtime data.

Indexes: telemetry(zone_id,observed_at DESC), telemetry(device_id,received_at DESC), device_states(device_id,received_at DESC), images(zone_id,captured_at DESC), inference_jobs(status,lease_until,created_at), alerts(zone_id,last_seen_at DESC), commands(zone_id,issued_at DESC), irrigation_events(zone_id,received_at DESC), detections(result_id). Keyset pagination with timestamp + UUID tie-breaker. Retention 30d images/90d telemetry proposed, explicitly configurable; preserve evidence referenced by active alerts and research holdouts, delete safely with DB/storage reconciliation and backup. Never silently remove data during tests.

## 5. Integrity tests

Validate ranges/null semantics, unique IDs, ownership, invalid class mapping, bbox bounds, duplicate job/command/event, configuration version conflicts, alert dedup, migration rollback on test DB, image cleanup on DB failure and retention reference integrity. Use synthetic fixtures labeled as such. P4 migration names and actual SQL to be recorded in changelog. See API-CONTRACTS for wire shape and ARCHITECTURE for state semantics.
