# AI-Assisted Crime Scene Investigation and Evidence Analysis System

An investigator-oriented system for organizing crime-scene information, detecting visual objects, managing evidence, reconstructing spatial and temporal relationships, and identifying potential contradictions across case records.

The system combines deterministic processing, computer vision, structured data management, and LLM-assisted analysis. Investigative decisions remain strictly under human control.

## Project Status

| Component | Status | Contract Reference |
|---|---|---|
| **Module 1 — LLM Analysis Engine** | **FROZEN & VERIFIED** | [docs/LLM_MODULE_HANDOVER.md](docs/LLM_MODULE_HANDOVER.md) |
| **Module 2 — Candidate Detection (`facebook/sam3`) & Evidence Management** | **COMPLETE & LIVE-VERIFIED (`CONDITIONAL PASS`)** | [docs/SAM3_MODULE_HANDOVER.md](docs/SAM3_MODULE_HANDOVER.md) *(Legacy: [docs/YOLO_MODULE_HANDOVER.md](docs/YOLO_MODULE_HANDOVER.md))* |
| **Module 3 — OpenCV Planar Spatial Mapping** | **IMPLEMENTATION COMPLETE & SYNTHETICALLY VERIFIED (`CONDITIONAL FREEZE`)** | [docs/SPATIAL_MAPPING_MODULE_HANDOVER.md](docs/SPATIAL_MAPPING_MODULE_HANDOVER.md) |
| **Module 4 — Timeline Reconstruction** | **COMPLETE (`CONDITIONAL PASS`)** | [docs/CASE_CONTEXT_TIMELINE_HANDOVER.md](docs/CASE_CONTEXT_TIMELINE_HANDOVER.md) |
| **Module 5 — Case Context & Shared Persistence** | **COMPLETE (`CONDITIONAL PASS`)** | [docs/CASE_CONTEXT_TIMELINE_HANDOVER.md](docs/CASE_CONTEXT_TIMELINE_HANDOVER.md) |
| **Module 6 — Forensic PDF Report Generation** | **COMPLETE (`CONDITIONAL FREEZE` — `22/23` Local Gates PASS)** | [docs/REPORT_GENERATION_MODULE_HANDOVER.md](docs/REPORT_GENERATION_MODULE_HANDOVER.md) |
| Module 8 — Investigator Application Interface | Planned | [full _roadmap.md](full%20_roadmap.md) |

*Module numbering follows the existing project roadmap. Module 7 is not currently defined in the approved module structure.*

## 4-Document Architecture

The project operates under a concise 4-document governance model:

| Document | Role |
|---|---|
| [README.md](README.md) | Permanent entry point, project status, core principles, and repository layout |
| [full _roadmap.md](full%20_roadmap.md) | Complete multi-module roadmap, sequence, and cross-module completion criteria |
| [PROJECT_BRIEF.md](PROJECT_BRIEF.md) | Active module specification (Module 6 R0–R10 Complete — `CONDITIONAL FREEZE`) |
| [PLAN.md](PLAN.md) | Living operational record, verified facts, active milestones, and decision ledger |
| [docs/LLM_MODULE_HANDOVER.md](docs/LLM_MODULE_HANDOVER.md) | Permanent frozen contract specification for Module 1 |
| [docs/YOLO_MODULE_HANDOVER.md](docs/YOLO_MODULE_HANDOVER.md) | Historical frozen contract for legacy YOLOv8 baseline (preserved for compatibility) |
| [docs/SAM3_MODULE_HANDOVER.md](docs/SAM3_MODULE_HANDOVER.md) | Permanent frozen contract specification for Module 2 (`facebook/sam3`, `CONDITIONAL PASS`) |
| [docs/CASE_CONTEXT_TIMELINE_HANDOVER.md](docs/CASE_CONTEXT_TIMELINE_HANDOVER.md) | Permanent handover specification for Shared Persistence, Case Context (Module 5), Timeline (Module 4), Prompt Builder & CLI (`CONDITIONAL PASS`) |
| [docs/SPATIAL_MAPPING_MODULE_HANDOVER.md](docs/SPATIAL_MAPPING_MODULE_HANDOVER.md) | Permanent handover specification for Module 3 OpenCV Planar Spatial Mapping (`CONDITIONAL FREEZE`) |
| [docs/REPORT_GENERATION_MODULE_HANDOVER.md](docs/REPORT_GENERATION_MODULE_HANDOVER.md) | Permanent handover specification for Module 6 Forensic PDF Report Generation (`CONDITIONAL FREEZE`) |

## Architecture

The project is organized as independent modules under `src/`:

- **LLM Analysis (`src/analysis/`, `src/llm/`, `src/workflow/`):** Deterministic structural checks and validated semantic contradiction analysis. (Module 1 — Frozen).
- **Candidate Detection (`src/yolo/`):** Open-vocabulary `facebook/sam3` inference package contract, 3-layer forensic vocabulary, deterministic post-processing, investigator review, and evidence management (Module 2 — Frozen `CONDITIONAL PASS`; YOLOv8 retired as active backend with legacy compatibility preserved).
- **Spatial Mapping (`src/spatial/`):** Deterministic 2D planar homography, EXIF-safe rectification, correlated NumPy Monte Carlo uncertainty, multi-photo comparison, SQLite persistence (Migration `3`), localhost Canvas workspace (`python -m src.spatial`), and Draft-07 exporter (`src/spatial/exporter.py`). (Module 3 — Implementation Complete & Synthetically Verified `CONDITIONAL FREEZE`; S10 physical mock-scene validation & GitHub CI pending).
- **Timeline Reconstruction (`src/timeline/`):** Pure-Python deterministic timeline ordering, precision tracking, and conflict preservation. (Module 4 — Complete `CONDITIONAL PASS`).
- **Case Context & Shared Persistence (`src/persistence/`, `src/case_context/`):** SQLite + managed-asset persistence, versioned notes, hybrid Groq extraction with deterministic validation, Module 2 SQLite bridge, Draft-07 Prompt Builder with 4,000-token budgeting, and 13-option integrated CLI (`python -m src.case_context`). (Module 5 — Complete `CONDITIONAL PASS`).
- **Report Generation (`src/reporting/`):** Read-only 5-module collector, ReportLab Platypus 10-section PDF composer (`Vera*.ttf`, clickable outline bookmarks, EXIF-safe visuals, confirmed-only `.npz` overlays, proportional metric scale bars), additive Migration `4` (`RPT###.R#` immutable revisions + SHA-256 integrity), CLI (`python -m src.reporting`), and localhost browser preview/download workflow inside `SpatialWorkspaceServer`. (Module 6 — Complete `CONDITIONAL FREEZE`, `22/23` local gates PASS; owner GitHub CI pending).
- **Application Interface:** Integrated investigator desktop workflow. (Module 8 — Planned).

Modules communicate through defined data contracts (`schemas/case_context.schema.json`) rather than depending directly on one another's internal implementations.

## Repository Structure

```text
project/
├── src/
│   ├── analysis/          # Module 1 — rules engine, validator, pipeline (frozen)
│   ├── llm/               # Module 1 — multi-provider client, rate limiter (frozen)
│   ├── workflow/          # Module 1 — request/response envelopes, store, adapter (frozen)
│   ├── yolo/              # Module 2 — SAM 3 detection, post-processing, review, evidence (frozen)
│   ├── spatial/           # Module 3 — OpenCV planar spatial mapping, uncertainty, Canvas UI, exporter
│   ├── persistence/       # Shared SQLite + managed binary asset persistence (Phases C0–C9 + Migrations 3–4)
│   ├── reporting/         # Module 6 — Forensic PDF report generation, immutable RPT###.R# revisions, CLI
│   ├── case_context/      # Module 5 — case context, hybrid extraction, SQLite YOLO bridge, prompt builder, CLI
│   └── timeline/          # Module 4 — deterministic timeline reconstruction
│
├── schemas/               # Shared data contracts (case_context.schema.json)
├── cases/                 # Case fixtures (C0–C7, C10–C14) and evaluation baselines
├── tests/                 # Automated test suites
├── scripts/               # Verification utilities (check_fixtures.py, check_refs.py)
├── reports/               # Evaluation and benchmark reports
├── docs/                  # Permanent module handover documents
│   ├── LLM_MODULE_HANDOVER.md
│   ├── YOLO_MODULE_HANDOVER.md
│   ├── SAM3_MODULE_HANDOVER.md
│   ├── CASE_CONTEXT_TIMELINE_HANDOVER.md
│   ├── SPATIAL_MAPPING_MODULE_HANDOVER.md
│   └── REPORT_GENERATION_MODULE_HANDOVER.md
│
├── PLAN.md                # Living operational record
├── PROJECT_BRIEF.md       # Active module specification (transitions to Module 3 next)
├── README.md              # Project entry point
└── full _roadmap.md       # Master roadmap
```

## Existing Module Baselines

The frozen modules maintain verified baselines:

- **Module 1 (LLM Analysis):** 163 passing tests, 13 valid case fixtures, 13 resolved references, 0 Pyrefly errors, live Groq evaluation completed (1.00 Tier A recall, 1.00 Tier B precision/recall). See [docs/LLM_MODULE_HANDOVER.md](docs/LLM_MODULE_HANDOVER.md).
- **Module 2 (`facebook/sam3` Detection & Evidence Management):** Roboflow Serverless SAM 3 primary backend live-verified (Step R2 complete on `IMG_001`: 2 batches, 82/82 `.npz` masks, zero Matplotlib, Draft-07 + Module 1 Tier A verified; Colab/Kaggle retained as backup), **270** full offline tests passing, and legacy YOLOv8 compatibility preserved. See [docs/SAM3_MODULE_HANDOVER.md](docs/SAM3_MODULE_HANDOVER.md) (and historical [docs/YOLO_MODULE_HANDOVER.md](docs/YOLO_MODULE_HANDOVER.md)).
- **Shared Persistence, Case Context (Module 5), Timeline (Module 4), Prompt Builder & Integrated CLI (`python -m src.case_context`):** Phases C0–C9 + pre-freeze hardening complete (`13/14` local gates PASS; unconditional freeze pending only owner Git commit/push & GitHub Actions CI): **307** offline tests passing, `13/13` fixtures & refs valid, `10/10` stub eval PASS, and live Groq `openai/gpt-oss-120b` v3 eval **PASS** across all 9 locked thresholds (`0` validator drops, `0.8824` precision, `1.0` recall/categorization/attribution/temporal/ref-validity/uncertainty, `0` leaks) + 2-request shared-limiter E2E verified. See [docs/CASE_CONTEXT_TIMELINE_HANDOVER.md](docs/CASE_CONTEXT_TIMELINE_HANDOVER.md).
- **Module 3 (OpenCV Planar Spatial Mapping — `python -m src.spatial`):** Phases S0–S9, S11 & Pre-Freeze Pass A/B complete (`29/31` local gates PASS; `CONDITIONAL FREEZE` pending S10 physical mock-scene validation & owner-managed GitHub Actions CI): **349** full offline tests passing (`13/13` fixtures & refs), real Chrome (`159.0.8154.58`) E2E verified (`0` console/page errors), concurrent `BEGIN IMMEDIATE` revision integrity verified, S9 43-scenario sweep (`331.6 ms`), `--mode boundary` (`PASS`, `11` boundary/MC scenarios), & locked synthetic acceptance **`PASS`** (`1.48e-15 m` ideal RMSE, `93.33%` matched uncertainty coverage, `83.33%` separate distorted coverage, `0` hard-invariant violations, all 8 EXIF orientations verified). See [docs/SPATIAL_MAPPING_MODULE_HANDOVER.md](docs/SPATIAL_MAPPING_MODULE_HANDOVER.md).
- **Module 6 (Forensic PDF Report Generation — `python -m src.reporting` + browser workflow):** Phases R0–R10 complete (`22/23` local gates PASS; `CONDITIONAL FREEZE` pending only Gate 23 — owner-managed GitHub Actions CI): **364** full offline tests passing (`13/13` fixtures & refs), `PyMuPDF` visual audit (`0` blank/clipped/overlapping blocks, `10` PDF outline bookmarks), 12-scenario practical suite + R9.6 benchmarks (`2,257.03 ms` complete 6-page PDF), preserved samples under `reports/samples/`, and real Chrome (`159.0.8154.58`) report E2E (`BROWSER_REPORT_E2E_PASS`, `0` console/page errors). See [docs/REPORT_GENERATION_MODULE_HANDOVER.md](docs/REPORT_GENERATION_MODULE_HANDOVER.md).

## Development Principles

1. Investigator decisions remain strictly authoritative.
2. Machine-generated detections are candidates, not established evidence.
3. Original photographs and source records remain immutable and read-only.
4. Every finding must be traceable to its source records via dotted references.
5. Modules communicate through explicit schema contracts without cross-module coupling.
6. Automated tests must execute completely offline without live external services.
7. Model outputs must pass validation gates before presentation.
8. No module independently determines guilt, intent, or criminal responsibility.

## Current Development Focus

- **Current Status:** Module 1 (`FROZEN & VERIFIED`), Module 2 (`CONDITIONAL PASS`), Shared Persistence / Case Context (Module 5) / Timeline (Module 4) (`CONDITIONAL PASS`), Module 3 OpenCV Planar Spatial Mapping (`IMPLEMENTATION COMPLETE & SYNTHETICALLY VERIFIED — CONDITIONAL FREEZE`; S10 physical mock-scene validation & owner GitHub Actions CI pending), and Module 6 Forensic PDF Report Generation (`COMPLETE — CONDITIONAL FREEZE`, `22/23` local gates PASS; owner GitHub Actions CI pending).
- **Next Active Module:** **Module 8 — Investigator Application Interface** *(and Module 3 Phase S10 physical mock-scene validation when owner photos are available)*.
