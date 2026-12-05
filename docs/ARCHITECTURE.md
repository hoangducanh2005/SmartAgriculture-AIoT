# System Architecture

Version 0.1 | Proposed architecture, not deployed.

## 1. Design principles

CV-first, modular monolith backend, asynchronous inference worker; MQTT for small device messages, HTTP for JPEG; PostgreSQL for metadata, local filesystem for image bytes in MVP. Local control remains independent of server CV. Start with LAN; expose externally only after security review. Avoid microservice complexity until justified.

## 2. Component diagram

```mermaid
flowchart LR
  S[Soil / air sensors] --> E[ESP32 controller]
  E --> P[DC pump driver]
  E <-->|MQTT| M[MQTT broker]
  C[ESP32-CAM] -->|HTTP JPEG| A[FastAPI backend]
  M <--> A
  A <--> D[(PostgreSQL)]
  A --> F[(Image storage)]
  W[CV worker YOLO11n] <--> D
  W --> F
  D --> R[Rule engine within backend worker]
  R --> D
  U[React dashboard] <-->|REST| A
```

Diagram is logical: worker accesses DB/job table and image storage; rule engine runs after inference or fresh telemetry, not via a database trigger. Inference jobs are claimed transactionally; a single worker is enough for MVP. Browser never connects directly to MQTT or ESP32.

## 3. Responsibilities

| Component | Responsibility | Non-responsibility |
|---|---|---|
| ESP32 controller | Sensor sampling, calibration, local safety state, pump actuation, MQTT | AI inference, database |
| ESP32-CAM | Capture JPEG, metadata, HTTP upload, bounded retry | YOLO inference |
| MQTT broker | Authenticated messaging, topic ACL, QoS 1 | Business rules |
| FastAPI | Auth, zone/device registry, ingestion, command creation, UI REST | Blocking GPU inference in request handler |
| CV worker | Claim jobs, decode, detect, store results | Actuate pump |
| Rule engine | Time-aware sensor/CV assessment, alert dedup, recommendations | Definitive diagnosis or direct CV-based actuation |
| PostgreSQL | Durable records and constraints | Raw image blobs |
| Image storage | Original JPEG and optional overlay | Public unrestricted access |
| React | Read data, display status, submit operator requests | Safety authority |

## 4. Runtime flows

### 4.1 Telemetry and auto irrigation

ESP32 reads calibrated sensor values → validates → evaluates local AUTO state and safety conditions → publishes telemetry/state → backend deduplicates and persists → dashboard polls latest. Network loss does not prevent valid local auto control; stale/invalid local soil data, invalid config or reset keep pump OFF. Automatic irrigation uses only local sensor rule, not the CV model.

### 4.2 Capture and CV

Camera creates stable image_id and timestamp → authenticated multipart upload → backend verifies JPEG, limit and ownership → stores image and transactional job (reconcile orphaned file on failure) → returns 202 → worker claims job → predicts → persists result/detections atomically → rule engine checks matching zone and nearest fresh sensor → alert/assessment → dashboard reads results. No detections and unusable image are distinct. Retrying same image_id and bytes returns existing job; conflict if bytes differ.

Job state queued → processing → succeeded/failed; lease and attempt count allow recovery after worker crash. Retry transient errors at most 3 total attempts; deterministic decode/validation failure is terminal. Successful unusable/no_detections is still a valid inference outcome, not technical failure. Result idempotency by image+model+config. Use a DB transaction/row locking to claim; no Redis required initially.

### 4.3 Manual irrigation

Operator clicks START or STOP → backend validates authorization and zone/device status → durable command + outbox → MQTT publish non-retained → controller validates command ID, target, expiry, config and safety → ACK → executes and reports final result → backend updates command state → UI displays result. START switches device to MANUAL only through a valid explicit operator command; STOP is priority and sets OFF. Re-enable AUTO explicitly. Never infer success from publish or ACK alone. A backend timeout can mean unknown execution; do not send a new START automatically. Device enforces its own timer.

## 5. Pump control state machine

Modes: OFF, AUTO, MANUAL. Physical output: OFF or ON. Boot starts mode OFF/output OFF; after verified local config, sensor health and explicit operator enable, enter AUTO. Local auto trigger requires soil moisture below low threshold for consecutive valid samples; stop at upper threshold or max pulse, whichever first. Cooldown allows water absorption. Sensor invalid/stale, watchdog failure, invalid configuration, limit exceeded or STOP forces output OFF; fault recovery requires healthy inputs and explicit re-enable for latched faults. All starts (AUTO/MANUAL) obey max runtime, cooldown, cumulative budget and local safety. Manual duration must be supplied and bounded. STOP must interrupt immediately and is idempotent. Use monotonic timer for local runtime, not wall clock. Persist budget and recent command IDs across reboots or lock out starts until state safely reconciled. No relay assumed until hardware selection; driver output default OFF at electrical boot.

Provisional lab configuration (not agronomic advice): telemetry 30s, control sampling 2s, 3 consecutive valid samples, low/high 30/45 relative calibrated %, pulse max 5s, cooldown 120s, rolling 24h budget 60s, local soil sample max age 10s. Verify pump flow and soil calibration before enabling; choose conservative limits for real setup. No flow sensor: runtime only, not delivered volume. Emergency stop physically disconnects pump DC power if necessary. Use approved low-voltage supply, protection against inductive load and water exposure.

## 6. Recommendation rules

Rule set v0.1, configurable per zone; all thresholds are experimental. Use nearest valid sensor observation at or before capture within 90s, valid clock; don't substitute later data silently. Sensor-only alerts independent of CV. Rules return reasons/source IDs and severity.

| Rule | Condition | Output |
|---|---|---|
| R01 | Valid soil below low threshold | Soil dry; check irrigation and local AUTO status |
| R02 | Healthy detection + soil dry | Soil dry despite no visible disease on detected leaf; inspect plant |
| R03 | Disease detection above class threshold | Suspected disease, inspect affected leaf |
| R04 | Disease detection + air humidity above configured threshold | Suspected disease and humid environment; inspect ventilation/leaf |
| R05 | No detections/unusable/stale image | Insufficient visual evidence; check camera |
| R06 | Missing/stale/invalid sensor | Data unavailable; do not make combined claim |
| R07 | Soil above high threshold | Soil wet; review irrigation |

For R03/R04 use supported classes only, no automatic treatment. Group repeated alerts by zone/rule/class over configurable 60-minute window, retain evidence count and latest evidence. CV can show individual observations without issuing an alert. No yellow/h wilt stress rule unless future dataset supports those classes. Display confidence as model score, not diagnostic probability.

## 7. Deployment and observability

Developer laptop: PostgreSQL, MQTT broker and backend via Docker Compose or local install; CV worker in verified CUDA environment, React dev server. Later deploy with managed services if needed. Config through env vars (DATABASE_URL, MQTT_URL, MODEL_PATH, IMAGE_ROOT, JWT_SECRET); .env.example no secrets. Secrets not in firmware source; provision per device, broker ACL and HTTP auth. TLS for network outside isolated lab; rate-limit uploads and commands, path traversal prevention. Structured logs include correlation ID, device_id, command_id/image_id, errors; no secrets. Health checks for DB/broker/worker, model loaded, storage free. Backup DB + image directory with matching manifest; retention configurable, proposed images 30 days, telemetry 90 days; don't delete pilot evidence without explicit approval.

## 8. References / pending decisions

ESP camera: https://github.com/espressif/esp32-camera (PSRAM generally required above CIF JPEG; verify board). FastAPI: https://fastapi.tiangolo.com/ . MQTT spec: https://docs.oasis-open.org/mqtt/mqtt/v3.1.1/ . Confirm actual hardware and calibrations P3, auth and deployment details P4, model taxonomy C1. API and schema in adjacent documents are draft contracts to implement at P3–P5.
