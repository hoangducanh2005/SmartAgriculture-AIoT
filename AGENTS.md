# AGENTS.md — Coding Agent Rules

## 1. Read order

AGENTS.md → README.md → CHANGELOG.md → docs/PRD.md → docs/DEVELOPMENT-PLAN.md → docs/CV-PIPELINE.md → docs/ARCHITECTURE.md → docs/API-CONTRACTS.md → docs/DATA-SCHEMA.md. Read actual code/tests before changing. Current baseline is documentation only; no phase completed.

## 2. Execution policy

- Work on the assigned phase/task only. Default first assignment P1; do not implement all phases at once. If contract conflicts, surface conflict, propose minimal fix and update related docs after agreement. Do not invent features or data.
- Plan small changes, implement, test, report. Avoid destructive shell commands, unrequested system-level installs, credential exposure, or changing unrelated code. Ask before destructive changes, paid services, hardware actuation, or dataset redistribution.
- No fabricated stats, metrics, labels, citations, test results, or hardware compatibility. Report BLOCKED when required resource is missing. Never mark task completed on code existence alone.
- Pin runtime versions from actual environment. Store reusable configs, seed, dataset revision, git hash and logs. Do not train official baseline before C1; smoke test only when data validation passes and phase is approved.
- Raw datasets immutable. Never tune on TEST. Avoid duplicate leakage. Do not silently drop unknown labels or fix invalid boxes. Document class-map changes and obtain approval before freezing.
- Keep model inference separate from transport/UI and pump control. CV never directly starts pump. Device safety overrides remote commands; do not disable timeout/cooldown or test real pump without supervised authorization. Use mock device and load tests first.
- All secrets through env/provisioning; no passwords/tokens in code, examples, logs. Do not commit dataset/weights/runs. Read upstream license; keep attribution. No unverified third-party downloads executed blindly.
- Use clear typed Python, modular functions, deterministic paths, meaningful errors, testable pure conversion functions. Validate API and MQTT payloads, maintain backward compatibility, and update contract docs with changes. Use schema migrations; no destructive production SQL.

## 3. P1 specific deliverables

Environment report, raw dataset provenance, audit scripts and tests, actual data audit report/stats/previews, proposed class map, approved processed dataset and manifest, validation checks. Document exact commands and dependencies. If audit reveals class imbalance, propose smaller taxonomy rather than making unsupported claims.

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
