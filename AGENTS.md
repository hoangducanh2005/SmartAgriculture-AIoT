# AGENTS.md — Coding Agent Rules

## 1. Read order

AGENTS.md → RULES.md → README.md → docs/PRD.md → docs/DEVELOPMENT-PLAN.md → CHANGELOG.md. PRD and DEVELOPMENT-PLAN are the official requirements (AGM-HS + MobileNetV3-Small, `healthy`/`stressed`); the PlantDoc/YOLO direction and its docs were removed in P0. Read actual code/tests before changing; phase status is in README.md and CHANGELOG.md.

## 2. Execution policy

- Work on the assigned phase/task only (P0–P4 in order, P5 optional); do not implement all phases at once. If contract conflicts, surface conflict, propose minimal fix and update related docs after agreement. Do not invent features or data.
- Plan small changes, implement, test, report. Avoid destructive shell commands, unrequested system-level installs, credential exposure, or changing unrelated code. Ask before destructive changes, paid services, hardware actuation, or dataset redistribution.
- No fabricated stats, metrics, labels, citations, test results, or hardware compatibility. Report BLOCKED when required resource is missing. Never mark task completed on code existence alone.
- Pin runtime versions from actual environment. Store reusable configs, seed, dataset revision, git hash and logs. Train only on the validated manifest (`data/manifests/agm_hs.csv`); smoke-test one batch first.
- Raw datasets immutable. Never tune on TEST. Avoid duplicate and same-source leakage. Do not silently drop unknown labels or images; every exclusion has a recorded reason. Class map is fixed by the PRD (0 healthy, 1 stressed); changes need approval.
- Keep model inference separate from transport/UI and pump control. CV never directly starts pump. Device safety overrides remote commands; do not disable timeout/cooldown or test real pump without supervised authorization. Use mock device and load tests first.
- All secrets through env/provisioning; no passwords/tokens in code, examples, logs. Do not commit dataset/weights/runs. Read upstream license; keep attribution. No unverified third-party downloads executed blindly.
- Use clear typed Python, modular functions, deterministic paths, meaningful errors, testable pure conversion functions. Validate API and MQTT payloads, maintain backward compatibility, and update contract docs with changes. Use schema migrations; no destructive production SQL.

## 3. Phase deliverables

See docs/DEVELOPMENT-PLAN.md. P1 (done): provenance `data/manifests/agm_hs.provenance.json`, manifest `data/manifests/agm_hs.csv`, audit `reports/cv/data-audit.md` + `data-stats.json`, scripts `src/cv/download.py`, `src/cv/prepare.py`, tests in `tests/`. Document exact commands and dependencies in README.md.

## 4. End-of-task report template

```
Task / Phase:
Status: PASS | FAIL | BLOCKED | BASELINE_ONLY
Changes:
Files created/modified:
Commands executed:
Tests and real results:
Artifacts / metrics / provenance:
Known limitations / blockers:
Next checkpoint and decision needed:
```

Update CHANGELOG.md only with verified changes. Do not claim work ran if only instructions were written. Maintain a clean git diff; use commits only when requested/authorized.
