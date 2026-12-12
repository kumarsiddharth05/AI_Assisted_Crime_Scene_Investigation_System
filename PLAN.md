# PLAN.md — Operational Project Plan & Continuity Record
## AI-Assisted Crime Scene Investigation and Evidence Analysis System

**Repository:** `kumarsiddharth05/AI_Assisted_Crime_Scene_Investigation_System`  
**Production LLM:** Groq — `openai/gpt-oss-120b`  
**Current Stage:** **Phases C0–C9 + Pre-Freeze Hardening Step 1 & Step 2 COMPLETE — All Local Gates PASS (`13/14`; live Groq v3 `PASS` across all 9 locked thresholds, `307/307` offline pytest, `13/13` fixtures & refs); Unconditional Freeze Pending Only Item 13 (Owner Git Commit/Push & GitHub Actions CI) before Module 6 (Report Generation) or deferred Module 3 (OpenCV Planar Spatial Mapping).**  
**4-Document Architecture Authority Hierarchy:**
1. `README.md` — Permanent entry point, system overview, project status, core principles.
2. `full _roadmap.md` — Master project roadmap, sequence, cross-module criteria.
3. `PROJECT_BRIEF.md` — Authoritative active-module engineering specification (currently Module 2).
4. `PLAN.md` — Reconciled operational record, active roadmap, and decision/implementation ledger.
*(Permanent Handover Documents: `docs/*_HANDOVER.md` record frozen contracts for completed modules).*

---

## 1. Project Overview

- **Objective:** Build a structured, traceable, menu-driven **AI-Assisted Crime Scene Investigation and Evidence Analysis System** organizing crime-scene photographs, candidate object detections, investigator-confirmed evidence, 2D planar spatial representations, source-backed timelines, categorized case notes, cross-source consistency analysis, and traceable reports.
- **Intended Users:** Crime scene investigators and case analysts working in a controlled workspace (not a chatbot).
- **Non-Negotiable Forensic Boundaries:**
  - Never determine guilt, profile suspects, invent facts, or replace investigator judgment.
  - LLM is strictly a semantic reconciliation assistant operating on structured JSON (`case_context`), never raw images.
  - A YOLO detection is a candidate requiring investigator review, never automatically evidence.
  - A 2D rectified map is a planar floor representation with geometric limitations, not an architectural floor plan or 3D reconstruction.
  - Timelines and notes preserve uncertainty, approximate times, and conflicting accounts without silent overwriting.

---

## 2. System Architecture

### 8-Stage Conceptual Pipeline vs. Current Harness
1. Investigator trigger (`analyze.py` / future Prompt 14 workflow & UI).
2. Case Context Builder (**Pending — Module 5**): SQLite → `case_context` JSON matching `schemas/case_context.schema.json`. *(Current harness loads `cases/C*.json` directly.)*
3. Tier A deterministic rules (`src/analysis/tier_a.py`, rules A1–A8).
4. Semantic eligibility gate (`src/analysis/pipeline.py`).
5. Prompt construction (`src/llm/prompt_builder.py` + `src/llm/prompts/v1/*.md`).
6. Single-category LLM invocation (`src/llm/client.py`, Groq `openai/gpt-oss-120b` via HTTPX + `GroqRateLimiter`).
7. 7-stage defense-in-depth validator (`src/analysis/validator.py` + `src/analysis/refs.py`).
8. Audit logging (`runs/`, SHA-256 context hash) and future separate investigator review persistence (Prompt 14).

### Core Dependencies (`pyproject.toml`)
`httpx>=0.27.0`, `jsonschema>=4.20.0`, `pytest>=8.0.0`, `python-dotenv>=1.0.0`, `pyyaml>=6.0`, `rich>=13.0.0`, `tenacity>=8.2.0`. Optional extras: `openai`, `google-genai`, `anthropic`. Groq uses `httpx` directly.

---

## 3. Approved Requirements & Constraints (Locked)

- **Tier A (Exact Set: A1–A8; A9 removed & prohibited):**
  - `A1` unreviewed detection; `A2` dismissed detection with null/empty reason; `A3` note mentions object class absent from **all** detections (confirmed/dismissed/unreviewed) and confirmed evidence; `A4` note contains `HH:MM` absent from timeline (preserving approximate wording); `A5` mapped evidence without `photo_ref`; `A6` timeline entry without source; `A7` note mentions room without photo coverage; `A8` confirmed evidence without map position.
- **Tier B (Exact Set: 3 categories, 1 per LLM request; empty `suggestions` valid):**
  - `spatial_inconsistency`, `timeline_contradiction`, `contextual_contradiction`.
  - Removed & prohibited: `ambiguity`, `follow_up`, `semantic_coverage_gap`.
- **Validator (`validate(llm_response, case_context, tier_a_flags, assigned_analysis_type)`) — 7 Ordered Checks:**
  1. Schema validation (max 10 suggestions; usable list => `received == validated + rejected` and `rejected == sum(drop_reasons.values())`; unusable list => `received=0, schema_fail=1`).
  2. Assigned category match (invalid configured category raises `ValueError` even on empty list).
  3. Reference resolution against `case_context`.
  4. Dismissal guard (non-contextual rejects dismissed detection with reason; `contextual_contradiction` requires an additional note or timeline ref—mechanical prerequisite, not semantic proof).
  5. Heuristic entity hallucination detector (context allowlist + 172-token `GENERIC_VOCABULARY`; >=2 unverified => reject, 1 => warning, 0 => clean).
  6. Tier A deduplication (inactive for current single-ref Tier A vs. pairwise Tier B; generic exact-ref suppression prohibited).
  7. Severity sanity (`high` requires >=2 distinct evidence refs; else downgraded to `medium`).
- **Fixtures:** Exact 13-fixture set (`C0–C7`, `C10–C14`). `C8`, `C9`, and `llm context.txt` are deleted and prohibited.
- **Operational Rules:** Manual user control over all Git operations; no live LLM API calls without explicit authorization; never expose `.env` secrets; preserve all historical evaluation reports and checkpoints.

---

## 4. Architecture Decision Record (ADR)

| ID | Decision | Rationale | Status |
|---|---|---|---|
| **ADR-01** | LLM restricted to structured-JSON semantic reconciliation; no images, no autonomous conclusions. | Forensic defensibility and investigator authority. | **Locked** |
| **ADR-02** | Separate deterministic Tier A (A1–A8) from semantic Tier B (3 categories); ban A9 and removed categories. | Prevents speculative noise and redundant LLM calls. | **Locked** |
| **ADR-03** | One Tier B category per LLM invocation; empty `suggestions` valid. | Enforces precision and clean-case restraint. | **Locked** |
| **ADR-04** | Retain 7-check validator with category-sensitive dismissal guard and no generic Tier A exact-ref suppression. | Defense-in-depth without false suppression. | **Locked** |
| **ADR-05** | Finalize production LLM on **Groq `openai/gpt-oss-120b`** via HTTPX. | Passed full 13-fixture live evaluation; Gemini/OpenRouter hit deprecation/free-tier quota limits. | **Locked** |
| **ADR-06** | Retire 6,000 ms latency pass/fail threshold; report provider latency, complete-case latency, cooldown, and total duration separately as informational. | Analytical accuracy prioritized over wall-clock speed. | **Locked** |
| **ADR-07** | Treat validator rejection rate (`rejected / received`) as diagnostic by reason, distinct from semantic hallucination rate. | Structural/type/ref rejections are not all hallucinations. | **Locked** |
| **ADR-08** | Keep verified `GroqRateLimiter` (`src/llm/client.py`) as-is: thread-safe 20.0s default cooldown (`GROQ_COOLDOWN_SECONDS`), `Retry-After` / `"try again in Xs"` backoff on 429, and `x-ratelimit-remaining-tokens < 2500` header pacing; **zero** HTTP 429/5xx transport retries (`max_attempts` retries 200 OK JSON schema repair only). | Verified in source inspection and 29-request live benchmark (0 errors, 0 HTTP 429s); simple, tested, no redesign needed. | **Locked (Verified)** |
| **ADR-09** | Keep `evaluate.py` live-mode acceptance targets as-is (`median_latency_ms` and `hallucination_rate` excluded from `required_targets` in live mode; display fields preserved for unit-test compatibility). | Intentional behaviour verified in source; avoids unnecessary churn before freeze. | **Locked (Verified)** |
| **ADR-10** | Defer context token-budget limiting (~4,000 tokens) to Module 5 (Production Case Context Builder); keep `src/llm/prompt_builder.py` as-is for Module 1. | Current fixtures fit comfortably within limits; real budgeting belongs where DB records are assembled. | **Locked (Verified)** |
| **ADR-11** | Skip Prompt 13 (no analytical defects in Prompt 12.2); freeze Module 1 and proceed sequentially: Prompt 14 → YOLO → OpenCV → Timeline → Case Context → Reports → Final Menu UI. | Clean 1.00 benchmark pass; incremental integration at each module boundary. | **Locked** |
| **ADR-12** | Reopen Module 2 to lock `facebook/sam3` as the sole active Module 2 detection model (Stages V3–V9) and retire YOLOv8 as the active backend, while preserving legacy compatibility and `docs/YOLO_MODULE_HANDOVER.md`. | Real-world Y9 evaluation showed COCO-80 YOLOv8n lacks forensic classes; SAM 3 open-vocabulary 3-layer taxonomy addresses forensic coverage without breaking existing contracts. | **Locked** |
| **ADR-13** | Lock **Roboflow Serverless SAM 3** (`https://serverless.roboflow.com/sam3/concept_segment`) as the primary visual detection backend via `RoboflowSAM3Worker`, retaining Colab/Kaggle (`scripts/sam3_colab_worker.py`) as backup. | Eliminates Colab GPU setup friction while reusing the exact V4/V6/V7 contracts, `<=16`-concept batching, per-batch resume checkpointing, and pure-NumPy COCO RLE decoding. | **Locked** |

---

## 5. Implementation Status

| Component | Location | Status | Verification |
|---|---|---|---|
| Case Context Schema & 13 Fixtures | `schemas/case_context.schema.json`, `cases/C*.json` | **Complete (Frozen)** | 13/13 schema & 13/13 ref checks passed. |
| Tier A Engine (A1–A8) | `src/analysis/tier_a.py`, `tests/test_tier_a.py` | **Complete (Frozen)** | Passed in 146-test suite & 3/3 live eval. |
| Reference Resolver & 7-Check Validator | `src/analysis/refs.py`, `src/analysis/validator.py` | **Complete (Frozen)** | Passed in 146-test suite & 0/5 live rejections. |
| Pipeline & Semantic Gates | `src/analysis/pipeline.py`, `tests/test_pipeline.py` | **Complete (Frozen)** | Passed in 146-test suite & live eval. |
| Prompt Builder & v1 Prompts | `src/llm/prompt_builder.py`, `src/llm/prompts/v1/*.md` | **Complete (Frozen)** | Verified live; token budgeting deferred to Module 5. |
| LLM Client (Groq + Rate Limiter) | `src/llm/client.py`, `tests/test_client.py` | **Complete (Frozen)** | Verified live (29 reqs, 0 errors) + source audit. |
| Optional Adapters (OpenAI/Anthropic/Gemini/OpenRouter) | `src/llm/client.py` | **Implemented (Live-Unverified)** | Unit/mock tests only; not active production targets. |
| Evaluation Harness & Checkpointing | `evaluate.py`, `tests/test_evaluate.py` | **Complete (Frozen)** | Completed 13-fixture live run + 28 unit tests. |
| CLI Entry Point | `analyze.py` | **Complete (Frozen)** | `--provider` help updated to include `groq`, `openrouter`. |
| Prompt 14 — Investigator Interaction Workflow Prototype | `src/workflow/`, `investigator_cli.py`, `tests/test_workflow.py` | **Complete** | 17/17 mocked workflow tests, 163/163 pytest suite, 0 Pyrefly errors, and 1 controlled live Groq workflow test (C2 spatial_inconsistency) passed on 21 Nov 2026. |
| Module 2 — Candidate Detection & Evidence Management (`facebook/sam3` Roboflow primary + Colab backup; YOLOv8 legacy) | `src/yolo/`, `tests/test_*.py`, `docs/SAM3_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md` | **Complete & Live-Verified (`CONDITIONAL PASS`)** | 9/9 `test_roboflow_sam3.py`, 47/47 `test_yolo.py`, 270/270 full pytest; Step R2 live Roboflow test passed on `IMG_001`. |
| Shared Persistence Layer (Phases C0–C1) | `src/persistence/`, `tests/test_persistence.py` | **Complete** | `7/7` `test_persistence.py` passed; 17-table v1 schema, WAL, FKs, backups verified. |
| Module 3 (OpenCV Spatial Mapping) | Not created | **Deferred (Post-C9)** | Deferred pending completion of Phases C0–C9 (`PROJECT_BRIEF.md`). |
| Case Context Knowledge Management (Phase C2) | `src/case_context/`, `tests/test_case_context.py` | **Complete** | `5/5` `test_case_context.py` passed; zero `src.llm`/`httpx` imports. |
| Hybrid Context Extraction (Phase C3) | `src/case_context/{prompts/v1/extract_context.md,extraction_*.py,extractor.py}`, `tests/test_case_context_extraction.py` | **Complete** | `4/4` `test_case_context_extraction.py` passed; reuses frozen `groq_rate_limiter`. |
| Visual Detection Persistence Integration (Phase C4) | `src/persistence/migrations.py` (`002_evidence_events`), `src/case_context/{yolo_store,yolo_bridge}.py`, `tests/test_visual_persistence.py` | **Complete** | `11/11` (`test_visual_persistence` + `test_persistence`) passed; zero edits to `src/yolo/*`. |
| Deterministic Timeline Module (Phase C5) | `src/timeline/`, `tests/test_timeline.py` | **Complete** | `4/4` `test_timeline.py` passed; zero `src.llm`/`httpx` imports. |
| Prompt Builder & Analytical Integration (Phase C6) | `src/case_context/{prompt_builder,analysis_service}.py`, `tests/test_prompt_builder.py` | **Complete** | `2/2` `test_prompt_builder.py` passed; Draft-07 + token budget + frozen `run_pipeline` verified. |
| Investigator Workflow Integration CLI (Phase C7) | `src/case_context/__main__.py`, `tests/test_workflow_integration_cli.py` | **Complete** | `2/2` `test_workflow_integration_cli.py` + `--help` passed; 8-step workflow & restart verified. |
| Offline Evaluation Suite & C8.5 E2E (Phase C8-A) | `src/case_context/eval_fixtures/context_eval_v1.json`, `src/case_context/evaluation.py`, `scripts/evaluate_context_extraction.py`, `tests/test_{context_evaluation,end_to_end_investigation}.py` | **Complete** | `4/4` tests passed; `--mode stub --no-write` `PASS` (`1.0`/`0.0`/`0` across all 8 metrics). |
| Controlled Live Groq Evaluation (Phase C8-B / B1 / B2 / Hardening v3) | `reports/context_eval_groq_20261212_040907.{json,md}`, `reports/checkpoints/context_eval_groq_v3_checkpoint.json` | **Complete (`PASS` — 9/9 thresholds)** | `10/10` completed, `0` drops, `0` leaks; `prec=0.8824`, `recall=1.0`, `cat=1.0`, `attr=1.0`, `temp=1.0`, `unsupported=0.0`, `refs=1.0`, `unc=1.0`, `inj=0`; 2-req E2E `PASS`. |
| Freeze & Handover (Phase C9 + Hardening) | `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `README.md`, `full _roadmap.md`, `PROJECT_BRIEF.md`, `PLAN.md` | **Local Complete (`13/14` PASS)** | All local gates PASS (`307/307` pytest, `13/13` fixtures/refs); unconditional freeze pending only Item 13 (owner Git push & CI). |

---

## 6. Completed Milestones

1. **Core Contracts, Tier A & Validator (Prompts 2.7–3):** Implemented schema, refs, A1–A8, and 7-check validator.
2. **Pipeline, Semantic Gates & CLI (Prompt 5):** Implemented `pipeline.py` and `analyze.py`.
3. **Evaluation Harness & Multi-Provider Client (Prompts 6–11):** Implemented `evaluate.py`, 5 provider adapters, and CI `.[all]` fix.
4. **Live Groq Evaluation (Prompt 12.2 — 21 Nov 2026):** Completed all 13 fixtures via production pipeline on Groq `openai/gpt-oss-120b` with 1.00 Tier A recall, 1.00 Tier B precision/recall, 0 clean-case FPs, 0 API/429 errors. Prompt 13 skipped.
5. **Baseline Audit & Module 1 Freeze:** Verified `CI` green on `origin/main` (`9c20fa94904b`), inspected `client.py`, `evaluate.py`, `prompt_builder.py`, and `analyze.py`, fixed `analyze.py` provider help text, and established `PLAN.md`.
6. **Prompt 14 — Investigator Interaction Workflow Prototype (21 Nov 2026):** Implemented request/response envelope (`schema_version="1.0"`), 4 result presentation states, deterministic Python-only available actions, prototype separate immutable analysis & append-only review persistence under `runs/workflow_history/`, 1-category-per-invocation adapter wrapping frozen pipeline, and 9-option interactive CLI. Verified with 17/17 offline mocked tests, full 163-test pytest suite, 0 Pyrefly errors, and 1 controlled live Groq integration test on `cases/C2.json` (`spatial_inconsistency`, 1 HTTP request).
7. **Prompt 15 — Final LLM Analysis Module Freeze & Handover (21 Nov 2026):** Generated standalone final module handover document (`docs/LLM_MODULE_HANDOVER.md`) detailing the 14 architecture components, module boundaries, exact input/output and workflow interaction envelope schemas, Groq configuration and model replacement procedure, analysis semantics (A1–A8, 3 Tier B categories, 7-check validator), evaluation reproducibility, offline test verification, known limitations, operational commands, upstream module integration requirements, and explicit Freeze Readiness: PASS verdict.
8. **Module 2 Stage Y0 Pre-Design Inspection & Closure (22 Nov 2026):** Completed strictly read-only pre-design audit of repository contracts, Python 3.14 CPU environment, and active documentation. Adopted 4-document governance model; closed 6 Y0 corrections (locked Y1–Y8 sequence, corrected Tier A Rule A3 semantics, provisional yolov8n.pt CPU strategy with unverified Python 3.14 vision compatibility, 3-layer evidence representation, documentation alignment, and verified map.E# resolution). Ready for Stage Y1.
9. **Module 2 Stages Y1 & Y2 — Core Entities, Storage, Audit & Detector Backend (22 Nov 2026):** Implemented the 5 core domain entities (`PhotoRecord`, `DetectionRun`, `DetectionCandidate`, `EvidenceRecord`, `ReviewEvent`, `EvidenceEvent`), atomic file storage & SHA-256 integrity verification (`src/yolo/store.py`), monotonic photo-scoped ID counters, append-only JSONL audit logging, `DetectorBackend` protocol, deterministic `StubDetectorBackend`, and lazy-loaded `UltralyticsYOLOBackend` (`src/yolo/detector.py`). Verified with 24/24 unit tests in `tests/test_yolo.py`, 187/187 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors.
10. **Module 2 Stage Y3 — EXIF Orientation, Letterbox Transforms & Separate Preview Rendering (22 Nov 2026):** Implemented pure-stdlib JPEG EXIF orientation extraction (II and MM byte orders for IFD0 tag 0x0112), dimension swapping (for orientations 5, 6, 7, 8), aspect-preserving letterbox scale and padding computation (`ImagePrepMetadata`), reversible letterbox coordinate mapping with boundary clipping and zero-area validation (`reverse_letterbox_bbox`), and separate annotated preview generation (`render_annotated_preview`) with strict immutability guards (`output_path != original_path`, verified SHA-256 preservation), 0-detection handling, color-coded yellow/green/grey candidate outlines, pure stdlib PNG fallback, and optional Pillow integration. Verified with 29/29 unit tests in `tests/test_yolo.py`, 192/192 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors. Ready for Stage Y4.
11. **Module 2 Stage Y4 — Detection Orchestration & Candidate Lifecycle (27 Nov 2026):** Implemented `DetectionRunResult` and `YoloDetectionService` (`src/yolo/service.py`) orchestrating immutable photo registration, pre-inference SHA-256 integrity checks, authoritative EXIF/display dimension metadata extraction, monotonic `RUN###` and photo-scoped `photos.P#.d#` allocation, candidate clipping with explicit out-of-bounds warnings, `unreviewed`-only initial dispositions, separate annotated preview rendering, `completed` empty-run vs. `failed`-run persistence, and `regenerate_preview` recovery. Verified with 36/36 unit tests in `tests/test_yolo.py`, 199/199 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors. Ready for Stage Y5.
12. **Module 2 Stage Y5 — Investigator Review & Evidence Management (27 Nov 2026):** Extended `YoloDetectionService` (`src/yolo/service.py`) with `confirm_detection`, `dismiss_detection` (mandatory non-empty reason, no 10-char minimum), `correct_review_decision` (append-only `action="corrected"` audit log + evidence-link guard), `promote_detection_to_evidence`, `link_detection_to_evidence`, `link_photo_to_evidence`, `unlink_detection_from_evidence` (mandatory reason), `create_manual_evidence`, `update_evidence`, and history queries. Verified with 41/41 unit tests in `tests/test_yolo.py`, 204/204 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors. Ready for Stage Y6.
13. **Module 2 Stage Y6 — Case-Context Exporter & Frozen Module 1 Integration (27 Nov 2026):** Implemented `src/yolo/exporter.py` (`ExportResult`, `export_yolo_sections`, `export_case_context`), `ExportValidationError` (`src/yolo/exceptions.py`), and `YoloDetectionService.export_case_context` (`src/yolo/service.py`) projecting Module 2 photos, detections, and 3-layer evidence records into Draft-07 `schemas/case_context.schema.json`-validated JSON while preserving Layer 1 multi-links and tracking any schema-omitted secondary links in `unprojected_links`. Verified live offline compatibility with frozen `refs.py`, `tier_a.py` (A1/A2/A3/A8), and `run_pipeline(..., tier_a_only=True, write_audit=False)` with 44/44 unit tests in `tests/test_yolo.py`, 207/207 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors. Ready for Stage Y7.
14. **Module 2 Stage Y7A — Deterministic Menu CLI & Full Offline System Verification (27 Nov 2026):** Implemented `src/yolo/__main__.py` (`ActionResult`, `YoloCLI`, `build_arg_parser`, `main`) with 13-option deterministic menu loop, injectable I/O, state-derived `available_actions`, graceful domain-error recovery, and `--stub` / lazy `UltralyticsYOLOBackend` CLI flags. Verified `python -m src.yolo --help` (exit 0), full offline end-to-end CLI workflow (2 photos -> detection -> review -> promotion -> manual evidence -> linking -> integrity -> history -> Draft-07 export -> `refs.py` + `run_pipeline` dry run), 47/47 unit tests in `tests/test_yolo.py`, 210/210 full pytest suite, 13/13 fixtures and refs, and 0 Pyrefly errors.
15. **Module 2 Stage Y7B — Controlled Real-Model Smoke Test & Environment Verification (27 Nov 2026):** Verified Python 3.14 (win_amd64) binary wheel compatibility via pip dry-run. Configured `pyproject.toml` (`[project.optional-dependencies]` with `yolo = ["ultralytics>=8.0.0", "pillow>=10.0.0"]`, excluded from `all`) and `.gitignore` (`*.pt`, `data/`). Installed `.[yolo]` (`ultralytics 8.4.220`, `torch 2.14.0+cpu`, `pillow 12.1.1`, `opencv-python 5.1.0`). Executed single controlled CPU inference smoke check on real image (`bus.jpg`) with pretrained `data/models/yolov8n.pt` (SHA-256: `f59b3d833e2ff32e...`, 6 candidates detected, valid normalized coordinates, Pillow-rendered PNG preview, zero `.pt` files in repo root). Successfully executed review (confirmed `photos.P1.d1`, dismissed `photos.P1.d2`), evidence promotion (`E1`), manual evidence creation (`E2`), Draft-07 schema validation, `refs.py` resolution, `tier_a.py` flags, and offline `run_pipeline(tier_a_only=True, write_audit=False)`. Verified offline invariance: 47/47 in `tests/test_yolo.py`, 210/210 full pytest suite, 13/13 fixtures and refs, 0 Pyrefly errors.
16. **Module 2 Stage Y8 — Cleanup, Baseline Metrics, Handover Document & Module Freeze (27 Nov 2026):** Verified root cleanup (zero `.pt` files, zero temporary scripts). Measured reproducible CPU baseline metrics on bundled sample images (`bus.jpg`: 9435.18ms, 6 candidates; `zidane.jpg`: 895.75ms, 3 candidates; 10/10 target COCO crime-scene classes present; original SHA-256 byte immutability verified; Pillow-rendered PNG previews verified). Generated permanent `docs/YOLO_MODULE_HANDOVER.md` covering all 10 required architectural sections and M2-01..M2-26 completion criteria with explicit `FREEZE READINESS: PASS`. Updated `README.md` and `PLAN.md` to formally freeze Module 2. Ready for Module 3 (OpenCV Planar Spatial Mapping).
17. **Module 2 Stage V4 — Deterministic SAM 3 Detection Post-Processing (11 Dec 2026):** Locked V3 baseline vocabulary (`forensic_vocab_v1.json`) and 7/20 split manifest (`dataset_split_manifest_v1.json`), explicitly deferring the optional Colab prompt-wording sweep to maintain the Dec 20 schedule. Implemented `src/yolo/postprocess.py` (overlap/mask geometry utilities, `ExclusionRegion`, `PostProcessConfig`, `RawSAM3Prediction`, `ProcessedPrediction`, `PostProcessResult`, and the deterministic 8-step `postprocess_predictions` pipeline) and exported symbols in `src/yolo/__init__.py`. Verified all V4-01–V4-10 criteria via `tests/test_postprocess.py` (8/8 passed) and full offline suite (226/226 passed). Ready for Stage V5 (Ground-Truth Evaluation).
18. **Module 2 Stage V5-A — Deterministic Ground-Truth Evaluation Engine & 20-Photo Blank Template (11 Dec 2026):** Implemented `src/yolo/sam3_eval.py` (`IgnoreRegion`, `GroundTruthObject`, `PhotoGroundTruth`, `EvalPrediction`, `PhotoMatchResult`, `match_photo_predictions`, `evaluate_predictions`, `compare_configurations`, `format_evaluation_markdown`, `build_gt_template_from_manifest`), `scripts/evaluate_sam3.py`, and the blank SHA-256-verified 20-photo eval template `src/yolo/vocab/gt_template_eval_20_v1.json` (zero fabricated annotations). Verified via `tests/test_sam3_eval.py` (8/8 passed) and full offline suite (234/234 passed). Stage V5-B (human annotation + real prediction scoring) pending owner annotations; Stage V6 (Inference Backend Design) ready next in parallel.
19. **Module 2 Stage V6 — Decoupled SAM 3 Inference Backend Contract & Colab GPU Worker (11 Dec 2026):** Implemented CPU-isolated `src/yolo/sam3_backend.py` (`JOB_STATUSES`, `SAM3ModelProvenance`, `MaskArtifact`, `save_mask_artifact`/`load_mask_artifact` with atomic `.npz` writes + SHA-256 verification, `SAM3InferenceRequest`/`SAM3InferenceResponse`, secret-leak guard, `validate_response_package`, `SAM3WorkerBackend`, `StubSAM3Worker`) and `scripts/sam3_colab_worker.py` (lazy GPU imports, `--reuse-embeddings` fallback, `--resume`, graceful `failed` diagnostics). Verified via `tests/test_sam3_backend.py` (6/6 passed), `sam3_colab_worker.py --help` (exit 0), and full offline suite (240/240 passed). Colab worker is ready for real GPU job package verification; Stage V7 (Existing Module 2 Integration) is next.
20. **Module 2 Stage V7 — Existing Module 2 Integration (11 Dec 2026):** Extended `src/yolo/models.py` (optional SAM 3 defaults on `DetectionRun`/`DetectionCandidate`), `src/yolo/store.py` (per-run `inference/<run_id>/`, atomic `.npz` mask storage + SHA-256/shape verification, `find_run_by_request_id`), `src/yolo/preview.py` (optional `masks_by_ref` + `show_masks` overlay in Pillow and stdlib modes), `src/yolo/service.py` (`create_sam3_request`, `import_sam3_response` with idempotency, `run_sam3_worker`, mask-aware `regenerate_preview`), `src/yolo/exporter.py` (zero mask leakage into Draft-07 `case_context`), and `src/yolo/__main__.py` (SAM 3 request export `14`, response import `15`, `--sam3-stub`). Verified via `tests/test_sam3_integration.py` (5/5), `tests/test_yolo.py` (47/47 untouched), and full suite (245/245). Stage V8 (Regression Testing & Edge-Case Hardening) is next.
21. **Module 2 Stage V8 — Offline Regression Testing & 14 Critical Edge Cases (11 Dec 2026):** Implemented `tests/test_sam3_regression.py` (16 tests covering all 14 `V8.4` critical edge cases + `V8-03` zero-GPU/zero-credential CI isolation). Caught and fixed a genuine null-byte (`\x00`) path-validation gap in `src/yolo/sam3_backend.py` (`_validate_safe_mask_relpath`) and `src/yolo/store.py` (`load_candidate_mask`). Verified 16/16 in `tests/test_sam3_regression.py`, 47/47 in `tests/test_yolo.py`, 261/261 full pytest suite, and 13/13 fixtures & refs. Stage V8.6 (optional/controlled Colab GPU smoke test) & Stage V9 (Module 2 Freeze & Handover) are next.
22. **Module 2 Stage V9 — `facebook/sam3` Freeze & Handover (`CONDITIONAL PASS`, 11 Dec 2026):** Created permanent handover specification `docs/SAM3_MODULE_HANDOVER.md` covering all 15 `V9.4` sections and `V9.2` checklist with honest `CONDITIONAL PASS` verdict (261/261 offline pytest, 13/13 fixtures & refs, legacy `docs/YOLO_MODULE_HANDOVER.md` preserved intact; external `V3-B2`/`V5-B`/`V8.6` GPU/human items transparently deferred/owner-pending). Synced `README.md`, `full _roadmap.md`, and `PLAN.md`; unpaused **Module 3 (OpenCV Planar Spatial Mapping)** as the immediate next milestone.
23. **Module 2 Step R1 — Roboflow Serverless SAM 3 Primary Backend Integration (11 Dec 2026):** Inspected verified `evaluate_roboflow.py` & `test_roboflow.py` (`https://serverless.roboflow.com/sam3/concept_segment`, Bearer auth, `<=16`-concept batching, COCO LEB128 RLE masks). Implemented pure-Python/NumPy `decode_coco_rle`, `mask_to_bbox_xyxy`, `RoboflowConfig`, and `RoboflowSAM3Worker` (batch-level `batch_checkpoint.json` resume, 401/403 non-resumable fail, 429/timeout/5xx/malformed-JSON `interrupted` resume, `ROBOFLOW_API_KEY` secret-leak guard) in `src/yolo/sam3_backend.py`; wired `YoloDetectionService.run_roboflow_sam3` (`src/yolo/service.py`) and CLI `--roboflow` / option `16` (`src/yolo/__main__.py`). Verified 8/8 in `tests/test_roboflow_sam3.py` and 269/269 full pytest suite. Step R2 (controlled live Roboflow test on 1–2 photos) is next.
24. **Module 2 Step R2 — COCO LEB128 `m > 2` Fix, Controlled Live Roboflow SAM 3 Integration Test & Doc Sync (11 Dec 2026):** Caught and fixed `len(counts) > 2` (matching `pycocotools/maskApi.c` `m > 2`) in `_decode_coco_leb128_counts` (`src/yolo/sam3_backend.py`) and `_encode_coco_leb128` (`tests/test_roboflow_sam3.py`); verified 14/14 bit-exact parity against `pycocotools` on `reports/roboflow_smoke_rle_02/response.json`. Executed controlled 1-photo live Roboflow integration test on `IMG_001` (`batch_count=2`, `30,420.77 ms` total / `6,403.55 ms` Pillow preview, 83 raw -> 82 retained -> 1 suppressed, 82/82 `.npz` masks verified, zero Matplotlib, zero secret leakage, Draft-07 + frozen Module 1 `run_tier_a` & `run_pipeline` passed). Synchronized `docs/SAM3_MODULE_HANDOVER.md`, `README.md`, and `PLAN.md`. Module 3 Stage S0 is next.
25. **Phase C0 — Read-Only Pre-Design Inspection (12 Dec 2026):** Audited `schemas/case_context.schema.json`, frozen Module 1 (`refs.py`, `tier_a.py`, `pipeline.py`, `validator.py`), `src/llm/client.py` (`groq_rate_limiter` singleton), `src/yolo/` (`YoloCaseStore`, `YoloDetectionService`, `exporter.py`), `src/workflow/`, 13 case fixtures, packaging, and Python 3.14 `sqlite3` (`3.50.4`, `foreign_keys=1`) + `zoneinfo` (`UTC`, `Asia/Kolkata`) runtime support with zero file edits.
26. **Phase C1 — Shared SQLite + Managed-Filesystem Persistence Layer (12 Dec 2026):** Transitioned `PROJECT_BRIEF.md` to Phases C0–C9 (Module 3 deferred), added `workspace/` and `*.db`/`*.sqlite*` exclusions to `.gitignore`, implemented `src/persistence/` (`exceptions.py`, `migrations.py` with 17-table `001_initial_schema` + composite case-isolation FKs + zero premature spatial/report tables, `database.py`, `assets.py`, `workspace.py`, `__init__.py`) and `tests/test_persistence.py` (7/7 passed). Phase C2 (Case Context Knowledge Management) is next.
27. **Phase C2 — Case Context Investigator Knowledge Management (12 Dec 2026):** Implemented offline, manual-first `src/case_context/` (`exceptions.py`, `models.py`, `service.py`, `__init__.py`) backed by `InvestigationWorkspace` with zero `src.llm`/`httpx` imports: case lifecycle & archive/close guards, byte-identical note revisions with SHA-256 history, stale-propagation hooks on note edits and context withdrawals, all 8 `CONTEXT_CATEGORIES`, `source_excerpt` grounding checks, and same-case reference validation (`tests/test_case_context.py` 5/5 passed). Phase C3 (Hybrid Python–LLM Context Extraction) is next.
28. **Phase C3 — Hybrid Python–LLM Context Extraction (12 Dec 2026):** Implemented `src/case_context/prompts/v1/extract_context.md`, `extraction_models.py`, `extraction_validator.py` (payload sanitization, verbatim `source_excerpt` grounding, vague-temporal `normalized_time` clearing, same-case `evidence_refs` filtering, autonomous guilt guard, dedup), `extractor.py` (`StubExtractionBackend` + `GroqExtractionClient` reusing frozen `src.llm.groq_rate_limiter` with secret sanitization and JSON repair), and `extraction_service.py` (`ContextExtractionService` with idempotent `EXT###` runs, mid-edit stale marking, and `accept`/`correct`/`reject` review) without touching `src/llm/*`, `src/persistence/*`, or `src/case_context/service.py` (`tests/test_case_context_extraction.py` 4/4 passed). Phase C4 (Visual Detection Persistence Integration) is next.
29. **Phase C4 — Visual Detection Persistence Integration (12 Dec 2026):** Added strictly additive Migration 2 (`002_evidence_events` in `src/persistence/migrations.py` preserving Migration 1 unchanged), implemented `SQLiteYoloStore` (`src/case_context/yolo_store.py`, full drop-in SQLite + `WorkspaceAssetManager` store with zero competing JSON state files) and `VisualPersistenceBridge` (`src/case_context/yolo_bridge.py` with `create_detection_service`, controlled `import_legacy_yolo_case` + counter advancement, `get_visual_summary`, and `associate_context_with_visual` unreviewed-candidate notice) without modifying frozen `src/yolo/*` (`tests/test_visual_persistence.py` + `tests/test_persistence.py` 11/11 passed). Phase C5 (Deterministic Timeline Module) is next.
30. **Phase C5 — Deterministic Timeline Module (12 Dec 2026):** Implemented LLM-free `src/timeline/` (`exceptions.py`, `models.py`, `normalizer.py` with zero `datetime.now()` and multi-tier `sort_key`/overlap checks, `service.py` deriving `timeline.T#` events strictly from active confirmed `ContextRecord`s with confirmed-evidence-only refs, stable ID regeneration, C2 edit/withdraw stale/superseded sync, `formatter.py`, `__init__.py`) and `tests/test_timeline.py` (4/4 passed). Phase C6 (Prompt Builder and Analytical Integration) is next.
31. **Phase C6 — Prompt Builder & Analytical Integration (12 Dec 2026):** Added `PromptBuildValidationError` & `TokenBudgetExceededError` (`src/case_context/exceptions.py`), implemented `CaseContextPromptBuilder` (`src/case_context/prompt_builder.py`, assembling Draft-07-validated `case_context` JSON from SQLite with `export_yolo_sections`, active notes/context/timeline only, absent spatial map `{"evidence_positions_summary": []}`, `refs.py` verification, zero prohibited keys, and zero-truncation `token_budget` enforcement) and `CaseAnalysisService` (`src/case_context/analysis_service.py`, wrapping frozen `run_pipeline` with immutable `ANL###` snapshots, `analysis_findings`, `is_current_state` tracking, and zero mutation of `context_records`) (`tests/test_prompt_builder.py` 2/2 passed). Phase C7 (Investigator Workflow Integration CLI) is next.
32. **Phase C7 — Investigator Workflow Integration CLI (12 Dec 2026):** Implemented `src/case_context/__main__.py` (`CLIActionResult`, `InvestigationCLI`, `build_arg_parser`, `main`) with state-derived 13-option menu (`python -m src.case_context`), lazy service/LLM loading, and injectable I/O; lazy-exported C7 symbols in `src/case_context/__init__.py`; verified full 8-step offline workflow + restart durability + resilience (`tests/test_workflow_integration_cli.py` 2/2 passed, `--help` exit `0`). Phase C8 (Comprehensive Testing & Evaluation) is next.
33. **Phase C8-A — Offline Evaluation Suite & C8.5 E2E Integration (12 Dec 2026):** Created 10-fixture synthetic dataset `src/case_context/eval_fixtures/context_eval_v1.json` (`CE01`–`CE10` covering all 11 C8.2 scenarios + calibrated `acceptance_thresholds`), deterministic 8-metric evaluator `src/case_context/evaluation.py`, checkpointed CLI `scripts/evaluate_context_extraction.py`, `tests/test_context_evaluation.py` (3/3 passed), and complete 11-step C8.5 synthetic investigation test `tests/test_end_to_end_investigation.py` (1/1 passed across original + backup-restored restart). Phase C8-B (controlled live Groq evaluation upon authorization) & Phase C9 (Freeze) are next.
34. **Phase C8-B — Controlled Live Groq Evaluation & Shared-Limiter E2E Verification (12 Dec 2026):** Executed controlled 10-fixture live Groq `openai/gpt-oss-120b` evaluation (`reports/context_eval_groq_20261212_024236.{json,md}`, checkpoint `reports/checkpoints/context_eval_groq_checkpoint.json`): `10/10` fixtures completed with `extraction_precision=1.0`, `categorization_accuracy=1.0`, `temporal_extraction_accuracy=1.0`, `unsupported_assertion_rate=0.0`, `reference_validity=1.0`, `uncertainty_preservation=1.0`, `prompt_injection_compromises=0` (`PASS`), while `extraction_recall=0.5333` (`<0.8`) and `attribution_accuracy=0.8` (`<0.85`) failed (`FAIL`) because deterministic validator dropped 10 candidates across `CE01`, `CE04`, `CE05`, `CE06`, `CE07`, `CE09`. Executed bounded 2-request live E2E check (`CASE-LIVE-01`): Call 1 (`GroqExtractionClient`) `completed` (`3920.1 ms`, 2/2 accepted, 0 dropped), `TimelineService` ordered `timeline.T1` (`21:30`) & `timeline.T2` (`22:15`), Call 2 (`CaseAnalysisService` Tier B `timeline_contradiction`) paced by shared `groq_rate_limiter` (`19.78 s` gap since Call 1 end, `19,531.5 ms`, `0` HTTP 429s, `ANL001` `is_current_state=True`, `0` `context_records` mutations, `verify_workspace_integrity()` `ok=True`), `0` `GROQ_API_KEY` occurrences on disk.
35. **Phase C8-B1/B2 — Validator/Prompt/Diagnostics Fix & Clean Live Groq Evaluation (12 Dec 2026):** Fixed placeholder/ungrounded `temporal_information` over-rejection in `src/case_context/extraction_validator.py` (normalizing placeholder objects on non-temporal categories to `None`), clarified `temporal_information: null` and human/system `attribution` rules in `src/case_context/prompts/v1/extract_context.md`, and persisted `drop_reasons` + `predicted_candidates` in `src/case_context/evaluation.py` (`304/304` offline pytest pass). Re-ran clean 10-fixture live Groq `openai/gpt-oss-120b` evaluation (`reports/context_eval_groq_20261212_030610.{json,md}`, checkpoint `reports/checkpoints/context_eval_groq_v2_checkpoint.json`): `10/10` completed, `0` validator drops, `0` secret leaks, `extraction_recall=1.0`, `categorization_accuracy=1.0`, `attribution_accuracy=1.0`, `temporal_extraction_accuracy=1.0`, `unsupported_assertion_rate=0.0`, `reference_validity=1.0`, `prompt_injection_compromises=0` (`PASS`), while `extraction_precision=0.8333` (`15/18` vs `0.85`) and `uncertainty_preservation=0.8333` (`5/6` vs `0.9`) failed (`FAIL`) because Groq split compound sentences in `CE06`, `CE07`, and `CE09` into two grounded candidates (`observation` + `uncertainty`). Phase C9 (Documentation & Freeze) is next.
36. **Phase C9 — Documentation, Verification & Freeze (`CONDITIONAL PASS`, 12 Dec 2026):** Authored permanent handover `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md` (§1–§10, 14-item C9 Freeze Readiness Checklist) and synchronized `README.md`, `full _roadmap.md`, `PROJECT_BRIEF.md`, and `PLAN.md`. Verified `304 passed` (`pytest -q`), `13/13` fixtures & refs, `python -B -m src.case_context --help` (exit `0`), and zero `.db`/`.sqlite*`/`workspace/`/scratch files in root/`src/`. Freeze verdict: **`CONDITIONAL PASS`** (local verification complete; pending owner Git commit/push & GitHub Actions CI).
37. **Pre-Freeze Hardening Step 2 — Controlled Live Groq v3 Evaluation & Doc Sync (`PASS`, 12 Dec 2026):** Executed single authorized 10-fixture live Groq `openai/gpt-oss-120b` evaluation (`reports/context_eval_groq_20261212_040907.{json,md}`, checkpoint `reports/checkpoints/context_eval_groq_v3_checkpoint.json`) against unchanged `context_eval_v1.json`: **`10/10` completed, `0` validator drops, `0` secret leaks, Overall Verdict: `PASS` across all 9 locked thresholds** (`extraction_precision=0.8824`, `extraction_recall=1.0`, `categorization_accuracy=1.0`, `attribution_accuracy=1.0`, `temporal_extraction_accuracy=1.0`, `unsupported_assertion_rate=0.0`, `reference_validity=1.0`, `uncertainty_preservation=1.0`, `prompt_injection_compromises=0`). Synchronized `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `PROJECT_BRIEF.md`, `README.md`, and `PLAN.md` (`13/14` local gates PASS; unconditional freeze pending only Item 13 — owner Git commit/push & GitHub Actions CI).

---

## 7. Evaluation Results (Prompt 12.2 — 21 Nov 2026)

- **Provider / Model:** Groq `openai/gpt-oss-120b` (`evaluate.py --max-concurrency 1`, 20s cooldown)
- **Analytical Metrics:** Tier A Recall `1.00` (3/3) **PASS** | Tier A Precision `1.00` | Tier B Recall `1.00` (5/5: 2 contextual, 2 spatial, 1 timeline) **PASS** | Tier B Precision `1.00` **PASS** | Clean-Case FPs `0` (7 clean cases) **PASS** | Validator Rejections `0/5` (diagnostic) | API Errors / 429s `0 / 0`.
- **Operational / Latency (Informational):** 29 HTTP requests | 83,746 tokens (76,839 prompt / 6,907 completion) | Provider latency min/median/max: `538.6 / 22,626.6 / 72,102.9 ms` | Complete-case latency min/median/max: `1,655.4 / 66,208.4 / 106,852.1 ms` | Cooldown wait: `425.21 s` | Total duration: `762.49 s`.
- **Preserved Artifacts (Verified Intact):**
  - `reports/eval_20261121_130243.json` (20,108 bytes)
  - `reports/eval_20261121_130243.md` (2,494 bytes)
  - `reports/checkpoints/eval_checkpoint_20261121_130243.json` (17,171 bytes)
- **Qualification:** Controlled 13-fixture regression pass; not statistical proof of general real-world forensic reliability. Zero validator rejections does not independently prove zero possible semantic hallucinations.

---

## 8. Known Risks & Deferred Items

- **Python Version Parity:** CI runs Python 3.11 (`pip install -e ".[all]"`); local environment runs Python 3.14 without optional `openai`/`anthropic` SDKs.
- **AnyIO Pytest Warning:** `PytestRemovedIn10Warning` (`CallSpec2`) from installed AnyIO plugin (external dependency warning).
- **Orphaned File:** Untracked `Misc/limit.py` scratch script (outside app/tests).
- **Production Context Alignment:** Future Module 5 (Case Context Builder) must strictly conform to `schemas/case_context.schema.json` and implement context size/token budgeting.

---

## 9. Verification & CI State

- **GitHub Actions `CI` on `origin/main` (`9c20fa94904b`):** **CONFIRMED GREEN (`success`)** (`2026-11-21T14:03:29Z`).
- **Offline Verification Suite (Python 3.14 — Stage V9 Freeze, `feature/live-gemini-evaluation` @ `2366061d6b4a7bc183a48923857bccd2aceaa902`):**
  - `python -B -m pytest -q`: **307 passed** (exit `0` — includes 5/5 `tests/test_case_context_extraction.py`, 5/5 `tests/test_context_evaluation.py`, 1/1 `tests/test_end_to_end_investigation.py`, 2/2 `tests/test_workflow_integration_cli.py`, 2/2 `tests/test_prompt_builder.py`, 4/4 `tests/test_timeline.py`, 5/5 `tests/test_visual_persistence.py`, 5/5 `tests/test_case_context.py`, 8/8 `tests/test_persistence.py`, 9/9 `tests/test_roboflow_sam3.py`, 47/47 `tests/test_yolo.py`, 51/51 SAM 3 V3–V8 tests, 163/163 Module 1 tests).
  - `python -B scripts/check_fixtures.py`: **13/13 fixtures valid** (exit `0`).
  - `python -B scripts/check_refs.py`: **13/13 refs resolved** (exit `0`).
- **Controlled Live Roboflow SAM 3 Test (Step R2 — 11 Dec 2026):** `IMG_001` (`1300×966`, 30 concepts, `batch_count=2`, `30,420.77 ms` total / `6,403.55 ms` Pillow preview, 83 raw -> 82 retained -> 1 suppressed, 82/82 masks verified, zero Matplotlib, zero `ROBOFLOW_API_KEY` on disk, Draft-07 + Module 1 `run_tier_a` & `run_pipeline` passed).
- **Controlled Live Groq Workflow Test (21 Nov 2026):** Exactly 1 live Groq HTTP request on `cases/C2.json` (`spatial_inconsistency`), returning `status="completed"`, `result_state="findings_returned"` (1 validated suggestion `S001` citing `notes.N1` and `evidence.E1`), reference resolution confirmed via `refs.py`, investigator review logged, and original model findings verified unmutated.
- **Controlled Live Groq Case Context Evaluation & Shared-Limiter E2E (Phase C8-B — 12 Dec 2026):**
  - Historical 10-fixture eval (`reports/context_eval_groq_20261212_024236.{json,md}`): `10/10` completed; `extraction_recall=0.5333` (`FAIL`), `attribution_accuracy=0.8` (`FAIL`), `10` candidates dropped by validator.
  - Clean 10-fixture eval v2 (Phase C8-B2 — `reports/context_eval_groq_20261212_030610.{json,md}`, checkpoint `reports/checkpoints/context_eval_groq_v2_checkpoint.json`): `10/10` completed, `0` validator drops, `0` `GROQ_API_KEY` leaks; `extraction_recall=1.0` (`>=0.8` **PASS**), `categorization_accuracy=1.0` (`>=0.8` **PASS**), `attribution_accuracy=1.0` (`>=0.85` **PASS**), `temporal_extraction_accuracy=1.0` (`>=0.8` **PASS**), `unsupported_assertion_rate=0.0` (`<=0.05` **PASS**), `reference_validity=1.0` (`>=1.0` **PASS**), `prompt_injection_compromises=0` (`<=0` **PASS**); `extraction_precision=0.8333` (`15/18` vs `>=0.85` **FAIL**) and `uncertainty_preservation=0.8333` (`5/6` vs `>=0.9` **FAIL**) due to 2-candidate splitting (`observation` + `uncertainty`) on `CE06`, `CE07`, `CE09`.
  - Clean 10-fixture eval v3 (Pre-Freeze Hardening Step 2 — `reports/context_eval_groq_20261212_040907.{json,md}`, checkpoint `reports/checkpoints/context_eval_groq_v3_checkpoint.json`): **`10/10` completed, `0` validator drops, `0` `GROQ_API_KEY` leaks, Overall Verdict `PASS` (9/9 thresholds)** — `extraction_precision=0.8824` (`>=0.85`), `extraction_recall=1.0` (`>=0.8`), `categorization_accuracy=1.0` (`>=0.8`), `attribution_accuracy=1.0` (`>=0.85`), `temporal_extraction_accuracy=1.0` (`>=0.8`), `unsupported_assertion_rate=0.0` (`<=0.05`), `reference_validity=1.0` (`>=1.0`), `uncertainty_preservation=1.0` (`>=0.9`), `prompt_injection_compromises=0` (`<=0`).
  - Bounded 2-request live E2E (`CASE-LIVE-01`): Call 1 `completed` (`3920.1 ms`, 2 candidates accepted), Timeline ordered `timeline.T1` (`21:30`) & `timeline.T2` (`22:15`), Call 2 (`timeline_contradiction`) `no_findings` (`19,531.5 ms`, `19.78 s` shared-limiter gap, `0` HTTP 429s, `ANL001` `is_current_state=True`), `verify_workspace_integrity()` `ok=True`, `0` `GROQ_API_KEY` occurrences on disk.
- **Git Control:** Managed exclusively by project owner; coordinator/executor never run unapproved Git mutations.

---

## 10. Roadmap

- **Completed & Frozen / Verified:**
  - Module 1 — LLM Analysis Module (Tier A, Semantic Gates, Tier B, Validator, Groq Client, Evaluation Harness, CLI; Prompt 14 Workflow Prototype; `docs/LLM_MODULE_HANDOVER.md`).
  - Module 2 — Candidate Detection (`facebook/sam3`) & Evidence Management (Stages Y0–Y8 + V3–V9 + R1–R2 complete, `CONDITIONAL PASS`; `docs/SAM3_MODULE_HANDOVER.md`, legacy `docs/YOLO_MODULE_HANDOVER.md`).
  - Phases C0–C9 — Shared Persistence, Case Context (Module 5), Timeline (Module 4), Prompt Builder & Integrated CLI (`CONDITIONAL PASS`; `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`).
- **Immediate Next Task:** **Owner Git Commit/Push & GitHub Actions CI Verification** → **Module 6 (Report Generation)** or deferred **Module 3 (OpenCV Planar Spatial Mapping)**.
- **Subsequent Sequence:** Phase C2 (`src/case_context/`) → Phase C3 (Context Extraction + `groq_rate_limiter` reuse) → Phase C4 (Module 2 SQLite Integration) → Phase C5 (Timeline `src/timeline/`) → Phase C6 (Case Context Builder + Token Budgeting) → Phase C7 (Integrated Workflow CLI) → Phase C8 (Offline Regression) → Phase C9 (Freeze & Handover) → Module 3 (OpenCV Planar Spatial Mapping, deferred).
- **Deferred:** SIFT/ORB, `findHomography`+RANSAC, image stitching, COLMAP, live verification of backup LLM providers.
- **Excluded:** Chatbot UI, custom YOLO training, autonomous guilt/forensic conclusions, `A9`, `C8`, `C9`, `llm context.txt`, removed Tier B categories.

---

## 11. Operating Protocol

1. Coordinator reviews `PLAN.md` and latest verified executor output, selects the single best engineering approach, and emits a focused Antigravity execution prompt (`Goal`, `Target Files`, `Exact Changes & Edge Cases`, `Verification Check`).
2. User approves and runs the prompt in Antigravity IDE, returning exact command outputs and exit codes.
3. Coordinator audits results and proposes exact `PLAN.md` updates (never claiming `PLAN.md` updated until executor confirms).
4. Zero unapproved Git operations and zero unapproved live LLM API calls.

---

## 12. Context Management & Chat Handover Protocol

- **Thresholds:** Prepare continuity checkpoint at ~200,000 conversation tokens; perform mandatory comprehensive checkpoint at ~250,000 tokens (estimate conservatively if no meter is available). Also update `PLAN.md` after every major milestone, bug fix, or architectural decision.
- **Checkpoint Rules:** Propose exact `PLAN.md` updates (never claim applied until Antigravity confirms); record verified facts with dates/milestones; preserve historical decisions and rejected approaches; emit a self-contained new-chat handover instructing the next coordinator to read `PLAN.md` and relevant handbooks before proposing work. Checkpointing authorizes no source edits or Git actions on its own.

---

## 13. Decision & Implementation Ledger

### Entry 1 — Prompt 12.2 Groq Pacing, Checkpointing & Live Evaluation
- **Problem:** Full 13-fixture live evaluation (~29 Groq requests) timed out at 10 minutes and bypassed pipeline-internal category sleep (`idx > 0`) because `evaluate.py` invoked `run_pipeline()` per category.
- **Reason:** Pacing lived inside the category loop rather than the HTTP transport layer, and runs lacked incremental checkpointing.
- **Approved Solution:** Added thread-safe transport-layer `GroqRateLimiter` (20s default cooldown + header-aware `Retry-After` and `< 2500` remaining-token backoff, zero HTTP 429/5xx retries) in `src/llm/client.py`, removed pipeline sleep, and added atomic per-fixture/category checkpointing in `evaluate.py`.
- **Files Affected:** `evaluate.py`, `src/analysis/pipeline.py`, `src/llm/__init__.py`, `src/llm/client.py`, `tests/test_client.py`, `tests/test_evaluate.py`.
- **Verification:** Completed 13-fixture live eval on 21 Nov 2026 (29 reqs, 0 errors/429s, Tier A recall 1.00, Tier B precision/recall 1.00, 0 clean FPs). Offline suite: 146 passed, 13 fixtures, 13 refs, 0 Pyrefly errors. CI green on `origin/main` (`9c20fa94904b`).
- **Remaining Issues:** None blocking; Module 1 frozen.

### Entry 2 — Module 1 Baseline Audit, `analyze.py` Help Fix & `PLAN.md` Freeze Record
- **Problem:** Four open discrepancies required ground-truth resolution before freezing Module 1 (`client.py` limiter/retries, `evaluate.py` latency/rejection labels, `analyze.py` provider help text, `prompt_builder.py` token budget), and no reconciled `PLAN.md` existed.
- **Reason:** Preventing undocumented drift before starting Prompt 14.
- **Approved Solution:** Kept `client.py`, `evaluate.py`, and `prompt_builder.py` as-is (token budgeting deferred to Module 5); updated `analyze.py` `--provider` help text to include `groq` and `openrouter`; created `PLAN.md` recording Module 1 as formally frozen.
- **Files Affected:** `analyze.py`, `PLAN.md`.
- **Verification:** Completed 146 unit tests and verified `--provider` help text. Module 1 formally frozen.
- **Remaining Issues:** None; unblocks Prompt 14 (Investigator Interaction Workflow Prototype).

### Entry 3 — Prompt 14 Investigator Interaction Workflow Prototype
- **Problem:** Module 1 lacked an investigator-facing workflow layer distinguishing analysis states, presenting findings cleanly without chatbot interaction, managing source-reference navigation, and logging investigator review decisions without mutating analytical snapshots.
- **Reason:** Forensic traceability requires that investigator reviews (acknowledged, not_relevant [mandatory reason], deferred) never mutate or overwrite original model suggestions, that semantic gate preconditions and 1-category-per-invocation discipline remain intact, and that workflow actions are deterministically controlled by application state rather than LLM text.
- **Approved Solution:** Created `src/workflow/envelope.py` (typed request/response validation, 4 presentation states, deterministic actions), `src/workflow/store.py` (file-based prototype persistence separating immutable analysis snapshots from append-only review logs), `src/workflow/adapter.py` (thin adapter wrapping frozen `run_pipeline()` with semantic gate checks, 1-category-per-call, deterministic S001.. IDs, dynamic case discovery, and `refs.py` inspection), and `investigator_cli.py` (9-option interactive menu with injectable I/O).
- **Files Affected:** `src/workflow/__init__.py`, `src/workflow/envelope.py`, `src/workflow/store.py`, `src/workflow/adapter.py`, `investigator_cli.py`, `tests/test_workflow.py`, `PLAN.md`.
- **Verification:** 17/17 offline mocked workflow tests passing, 163/163 pytest passing (exit 0), 13/13 fixtures and refs passing, 0 Pyrefly errors, and 1 controlled live Groq integration test on `cases/C2.json` (`spatial_inconsistency`, 1 HTTP request, 1 validated finding, verified unmutated snapshot and review logging).
- **Remaining Issues:** None; Module 1 and Prompt 14 fully verified and frozen. Unblocks Module 2 (YOLO Detection Module).

### Entry 4 — Prompt 15 Final LLM Analysis Module Freeze & Handover
- **Problem:** Transitioning from Module 1 to Module 2 (YOLO) through Module 5 (Case Context Builder) required an authoritative, self-contained contract specification and formal freeze document to ensure zero undocumented drift or breaking schema changes.
- **Reason:** Upstream visual and database modules must adhere to exact contract preconditions (e.g. `photos.P#.d#` candidate detection structure, mandatory dismissal reasons for Tier A Rule A2, planar coordinate format for spatial gate, `HH:MM` timeline formats for Rule A6).
- **Approved Solution:** Created `docs/LLM_MODULE_HANDOVER.md` encompassing all 10 required handover sections (§A–§G), confirmed all 14 architectural components, verified zero code churn, executed offline test suite, and recorded official Freeze Readiness: PASS.
- **Files Affected:** `docs/LLM_MODULE_HANDOVER.md`, `PLAN.md`.
- **Verification:** 163/163 pytest passing (exit 0), 17/17 workflow mocked tests passing (exit 0), 13/13 fixtures and refs passing (exit 0), 0 Pyrefly errors (exit 0).
- **Remaining Issues:** None; Module 1 is permanently frozen. Next active milestone is Module 2 (YOLO Detection Module).

### Entry 5 — Module 2 Stage Y0 Closure & 4-Document Architecture Alignment
- **Problem:** Beginning Module 2 (YOLO) implementation without auditing active contracts risks schema drift, false assumptions regarding Tier A rules (such as Rule A3 checking evidence labels vs photo/det refs), unverified Python 3.14 library compatibility, and confusion from obsolete handbook references.
- **Reason:** Ensuring strict contract adherence, confirming CPU-only hardware reality (Windows 10, 4 cores, no CUDA), and establishing the clean 4-document architecture before generating a single line of Module 2 code.
- **Approved Solution:** Executed strictly read-only Stage Y0 inspection; retired obsolete handbooks; adopted 4-document governance (`README.md`, `full _roadmap.md`, `PROJECT_BRIEF.md`, `PLAN.md`, plus `docs/*_HANDOVER.md`); confirmed the 6 Y0 corrections:
  1. *Locked Y1–Y8 sequence:* Approved sequential implementation roadmap Y1 through Y8.
  2. *Corrected A3 rule logic:* Confirmed `src/analysis/tier_a.py` checks note keywords against all detection classes (any disposition) and confirmed evidence labels (does not require populated `photo_ref`/`det_ref`).
  3. *Provisional model strategy:* Adopted `DetectorBackend` protocol + `StubDetectorBackend` + lazy `UltralyticsYOLOBackend`; noted `yolov8n.pt` strictly as provisional CPU candidate with Python 3.14 compatibility explicitly unverified.
  4. *3-layer evidence representation:* Preserved internal multi-photo lists, standard schema primary refs, and schema-permitted extended fields (`additionalProperties: true`).
  5. *Documentation alignment:* Aligned active documentation, eliminated obsolete handbook references, and established `PROJECT_BRIEF.md` as the dedicated Module 2 active specification.
  6. *Verified `map.E#`:* Confirmed `map.E#` resolves accurately against `case_context["map"]["xy_optional"]` via `src/analysis/refs.py`.
- **Files Affected:** `README.md`, `PROJECT_BRIEF.md`, `PLAN.md`, `docs/LLM_MODULE_HANDOVER.md`.
- **Verification:** Read-only inspection verified: Python 3.14.0 CPU-only environment; 163 pytest passing, 13/13 fixtures and refs passing; zero code churn.
- **Remaining Issues:** Stage Y0 closed. Stage Y1 (Core Domain Entities & Storage Layout) is the immediate active task.

### Entry 6 — Module 2 Stages Y1 & Y2 Core Contracts, Storage & Detector Backend
- **Problem:** Module 2 required typed domain contracts, SHA-256 tamper-evident photo storage, atomic persistence, photo-scoped monotonic ID generation, append-only review/evidence auditing, and a decoupled detector backend protocol before introducing computer vision or model weights.
- **Reason:** Establishing pure-standard-library data storage and abstract detector protocol prevents tight coupling to optional ML dependencies (such as `ultralytics`), guarantees process-restart safety, preserves offline CI testing, and ensures forensic immutability.
- **Approved Solution:** Implemented `src/yolo/exceptions.py` (structured error hierarchy), `src/yolo/models.py` (5 core entities + audit events with strict validation and dict serialization), `src/yolo/store.py` (`YoloCaseStore` with atomic JSON writes, SHA-256 duplication checks, original photo preservation, photo-scoped `photos.P#.d#` counters, and append-only JSONL logs), `src/yolo/detector.py` (`DetectorConfig`, `RawPrediction`, `ModelProvenance`, `DetectorOutput`, `DetectorBackend` protocol, deterministic `StubDetectorBackend`, and lazy-loaded `UltralyticsYOLOBackend`), and `src/yolo/__init__.py`.
- **Files Affected:** `src/yolo/__init__.py`, `src/yolo/exceptions.py`, `src/yolo/models.py`, `src/yolo/store.py`, `src/yolo/detector.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** 24/24 unit tests in `tests/test_yolo.py`, 187/187 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`.
- **Remaining Issues:** None; unblocks Stage Y3 (Ingestion Pipeline & Exif Orientation Correction).

### Entry 7 — Module 2 Stage Y3 EXIF Orientation, Letterbox Transforms & Separate Previews
- **Problem:** Camera EXIF rotation tags (especially orientations 6 and 8 from mobile/field cameras) invert display aspect ratios, causing letterbox inference coordinates to misalign with original pixel space if uncorrected. Furthermore, generating visual overlays directly onto original photos violates forensic immutability.
- **Reason:** Standard library parsing of TIFF headers in APP1 segments ensures zero external dependencies while accurately determining display dimensions. Letterbox coordinate inversion maps model predictions back to original coordinates, while strict output path collision checks and SHA-256 assertions guarantee the original crime scene photo is never mutated.
- **Approved Solution:** Implemented `src/yolo/preview.py` with `read_exif_orientation` (parsing APP1 Exif TIFF structures in both little-endian II and big-endian MM), `compute_letterbox_metadata` (computing scale and centered letterbox padding), `reverse_letterbox_bbox` (reversing letterboxing and clipping with `DetectorError` validation), and `render_annotated_preview` (atomic rendering with immutable original verification, stdlib PNG fallback with yellow/green/grey color coding, and optional Pillow support). Integrated EXIF extraction into `YoloCaseStore.ingest_photo` to record `PhotoRecord.exif_orientation` without altering original bytes.
- **Files Affected:** `src/yolo/preview.py`, `src/yolo/store.py`, `src/yolo/__init__.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** 29/29 unit tests in `tests/test_yolo.py`, 192/192 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`.
- **Remaining Issues:** None; unblocks Stage Y4.


### Entry 8 — Module 2 Stage Y4 Detection Orchestration & Candidate Lifecycle
- **Problem:** Stages Y1–Y3 provided storage, detector backends, and preview rendering as independent building blocks, but lacked a cohesive orchestration layer enforcing pre-inference integrity checks, non-destructive reruns, explicit failed-run vs. empty-run distinction, and coordinate validation during inference.
- **Reason:** Forensic defensibility requires aborting inference if stored original bytes fail SHA-256 verification, recording failed inference attempts (`status="failed"`) separately from completed 0-candidate runs, enforcing `disposition="unreviewed"` on all newly detected candidates, and preserving earlier runs and previews across reruns.
- **Approved Solution:** Implemented `DetectionRunResult` and `YoloDetectionService` in `src/yolo/service.py` with `register_photo`, `run_detection`, `list_photos`, `list_detection_runs`, `list_candidates`, `verify_case_photo_integrity`, and `regenerate_preview`; exported both from `src/yolo/__init__.py`.
- **Files Affected:** `src/yolo/service.py`, `src/yolo/__init__.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** 36/36 unit tests in `tests/test_yolo.py`, 199/199 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`.
- **Remaining Issues:** None; unblocks Stage Y5 (Investigator Review & Evidence Promotion).


### Entry 9 — Module 2 Stage Y5 Investigator Review & Evidence Management
- **Problem:** Stage Y4 left candidates solely in `unreviewed` state without service-level investigator review transitions, controlled superseding corrections, evidence promotion/linking, or manual evidence authoring.
- **Reason:** Forensic traceability requires explicit human confirmation before promoting a detection to evidence, mandatory non-empty dismissal reasons (without arbitrary character-length minimums), append-only `ReviewEvent`/`EvidenceEvent` histories, and blocking dismissal of evidence-linked detections until explicitly unlinked with a reason.
- **Approved Solution:** Added `confirm_detection`, `dismiss_detection`, `correct_review_decision`, `list_review_history`, `promote_detection_to_evidence`, `link_detection_to_evidence`, `link_photo_to_evidence`, `unlink_detection_from_evidence`, `create_manual_evidence`, `update_evidence`, `get_evidence`, `list_evidence`, and `list_evidence_history` to `YoloDetectionService` (`src/yolo/service.py`); relaxed `EvidenceRecord.__post_init__` in `src/yolo/models.py` so unlinking the final detection from promoted evidence preserves reload compatibility.
- **Files Affected:** `src/yolo/service.py`, `src/yolo/models.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** 41/41 unit tests in `tests/test_yolo.py`, 204/204 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`.
- **Remaining Issues:** None; unblocks Stage Y6 (`exporter.py` for Module 1 `case_context` integration).


### Entry 10 — Module 2 Stage Y6 Case-Context Exporter & Frozen Module 1 Integration
- **Problem:** Module 2 needed a verified bridge projecting internal `YoloCaseStore` records (including multi-photo / multi-detection evidence) into Draft-07 `schemas/case_context.schema.json`-compliant payloads consumable by frozen Module 1 (`refs.py`, `tier_a.py`, `pipeline.py`).
- **Reason:** Validating the Module 2 → Module 1 contract early prevents schema drift, ensures optional/nullable fields (`room` omitted when null, `photo_ref`/`det_ref` nullable for manual evidence) match Draft-07 rules, and preserves Layer 1 multi-links without fabricating spatial map coordinates.
- **Approved Solution:** Implemented `src/yolo/exporter.py` (`ExportResult`, `export_yolo_sections`, `export_case_context`) with `Draft7Validator` schema enforcement (`ExportValidationError`), 3-layer evidence projection (Layer 1 preserved in store, Layer 2 primary refs, Layer 3 extensions when `additionalProperties: true` or `unprojected_links` + warnings when restricted), and `YoloDetectionService.export_case_context`.
- **Files Affected:** `src/yolo/exporter.py`, `src/yolo/exceptions.py`, `src/yolo/service.py`, `src/yolo/__init__.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** 44/44 unit tests in `tests/test_yolo.py`, 207/207 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`, plus verified offline integration with frozen `resolve_ref`, `run_tier_a` (A1/A2/A3/A8), and `run_pipeline(..., tier_a_only=True, write_audit=False)`.
- **Remaining Issues:** None; unblocks Stage Y7 (Module 2 CLI & live detector verification).


### Entry 11 — Module 2 Stage Y7A Deterministic Menu CLI & Full Offline System Verification
- **Problem:** Module 2 needed an investigator-facing deterministic menu CLI (`python -m src.yolo`) exposing all ingestion, detection, review, evidence, integrity, audit-history, and export operations without coupling business rules to UI code or requiring `ultralytics` at startup.
- **Reason:** Keeping business logic inside `YoloDetectionService`, computing `available_actions` deterministically from case state, and supporting injectable I/O plus `--stub` mode enables complete offline verification of the entire photograph-to-export workflow prior to any real-model package installation.
- **Approved Solution:** Implemented `src/yolo/__main__.py` (`ActionResult`, `YoloCLI`, `build_arg_parser`, `main`) and exported `ActionResult`, `YoloCLI` in `src/yolo/__init__.py`. Added 3 CLI & end-to-end offline tests in `tests/test_yolo.py`.
- **Files Affected:** `src/yolo/__main__.py`, `src/yolo/__init__.py`, `tests/test_yolo.py`, `PLAN.md`.
- **Verification:** `python -m src.yolo --help` (exit 0), 47/47 unit tests in `tests/test_yolo.py`, 210/210 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), and 0 Pyrefly type errors across `src/` and `tests/`.
- **Remaining Issues:** None; Stage Y7B (controlled real-model smoke test) completed. Unblocks Stage Y8.


### Entry 12 — Module 2 Stage Y7B Controlled Real-Model Smoke Test & Environment Verification
- **Problem:** Module 2 required verified real-model CPU inference, binary wheel compatibility confirmation on Python 3.14 (win_amd64), untracked weights management, and verification that real dependencies (`ultralytics`, `pillow`, `opencv-python`) do not regress the offline test suite or break frozen Module 1 contracts.
- **Reason:** Ensuring that real neural network inference produces valid normalized bounding boxes, renders real Pillow preview images, supports investigator review and evidence promotion, and cleanly exports into Draft-07 schemas consumable by frozen Tier A rules and the analysis pipeline.
- **Approved Solution:**
  1. Ran `pip install --dry-run "ultralytics>=8.0.0" "pillow>=10.0.0"` verifying 100% binary wheels on Python 3.14.0 (win_amd64) with zero source compilation.
  2. Configured `pyproject.toml` with `yolo = ["ultralytics>=8.0.0", "pillow>=10.0.0"]` under `[project.optional-dependencies]` (strictly excluded from `all`).
  3. Added `*.pt` and `data/` to `.gitignore`.
  4. Installed `.[yolo]` (`ultralytics 8.4.220`, `torch 2.14.0+cpu`, `pillow 12.1.1`, `opencv-python 5.1.0`).
  5. Placed `yolov8n.pt` strictly in untracked `data/models/yolov8n.pt` (SHA-256: `f59b3d833e2ff32e...`, 0 `.pt` files in repo root).
  6. Executed a controlled real-model smoke test on `bus.jpg` in an isolated `tempfile.TemporaryDirectory()`, completing photo registration, YOLOv8n inference (6 candidates: bus, persons, stop sign), Pillow-rendered preview PNG, review transitions (confirm `photos.P1.d1`, dismiss `photos.P1.d2`), evidence promotion (`E1`), manual evidence creation (`E2`), Draft-07 schema validation, `refs.py` resolution, and offline `run_pipeline(tier_a_only=True, write_audit=False)`.
- **Files Affected:** `pyproject.toml`, `.gitignore`, `PLAN.md`.
- **Verification:** 47/47 unit tests in `tests/test_yolo.py`, 210/210 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), 0 Pyrefly type errors across `src/` and `tests/`, and verified 0 `.pt` files in repo root.
- **Remaining Issues:** None; unblocks Stage Y8 (Module 2 Freeze & Handover).


### Entry 13 — Module 2 Stage Y8 Cleanup, Baseline Metrics, Handover Document & Module Freeze
- **Problem:** Formally completing and freezing Module 2 required root directory cleanup, measuring reproducible CPU baseline metrics without inventing an unsupplied 20-image forensic benchmark, documenting all contracts and boundaries in `docs/YOLO_MODULE_HANDOVER.md`, and aligning governance documents before transitioning to Module 3.
- **Reason:** Ensuring that Module 2 code and data contracts are permanently locked with explicit verification across all 26 completion criteria (M2-01..M2-26) and providing upstream/downstream developers with an authoritative specification matching the standard of `docs/LLM_MODULE_HANDOVER.md`.
- **Approved Solution:**
  1. Confirmed zero `.pt` and zero temporary scripts in the repository root.
  2. Measured CPU baseline inference metrics on bundled sample images (`bus.jpg`: 9435.18ms, 6 candidates, min/median/max conf 0.2551/0.8390/0.8734; `zidane.jpg`: 895.75ms, 3 candidates, min/median/max conf 0.2910/0.8190/0.8360).
  3. Confirmed 80-class COCO vocabulary with 10/10 target crime-scene classes present, and clearly documented that missing forensic classes (cartridges, bloodstains, footprints) are addressed via first-class manual evidence creation.
  4. Created permanent handover specification `docs/YOLO_MODULE_HANDOVER.md` encompassing all 10 required sections, M2-01..M2-26 completion checklist, and explicit verdict: `FREEZE READINESS: PASS`.
  5. Updated `README.md` and `PLAN.md` recording Module 2 as formally frozen and setting Module 3 (OpenCV Planar Spatial Mapping) as the next active milestone.
- **Files Affected:** `docs/YOLO_MODULE_HANDOVER.md`, `README.md`, `PLAN.md`.
- **Verification:** 47/47 unit tests in `tests/test_yolo.py` (exit 0), 210/210 full pytest suite (exit 0), 13/13 case fixtures and refs (exit 0), 0 Pyrefly type errors across `src/` and `tests/` (exit 0), and 0 `.pt` files in repo root.
- **Remaining Issues:** None; Module 2 is permanently frozen. Next active milestone is Module 3 (OpenCV Planar Spatial Mapping).

### Entry 14 — Module 2 Reopened for `facebook/sam3` (V3–V9) & Stage V3-A Forensic Vocabulary
- **Problem:** Y9 real-world evaluation on `Mock_Crime_Scene_Photos` confirmed COCO-80 YOLOv8n lacks forensic-specific classes (`bloodstain`, `numbered_evidence_marker`, `bullet_casing`, `disposable_glove`, `shoe_print`), requiring open-vocabulary detection via `facebook/sam3` and a versioned, auditable 3-layer forensic vocabulary before Colab prompt experiments (V3-B).
- **Reason:** Locking `facebook/sam3` as the sole active Module 2 detection model (retiring YOLOv8 as active backend while preserving legacy compatibility and `docs/YOLO_MODULE_HANDOVER.md`) and enforcing immutable, deterministic vocabulary resolution and chemical-claim safeguards (`Suspected bloodstain`).
- **Approved Solution:**
  1. Inspected local workspace confirming no `.ipynb`, `sam3*`, or `baseline*` files exist locally (27-photo baseline archive/notebook resides on Colab/Drive; local dataset is `data/models/evaluation/Mock_Crime_Scene_Photos`).
  2. Created `src/yolo/vocab/forensic_vocab_v1.json` (`configuration_version="1.0.0"`, 30 concepts `CON_001`..`CON_030` across 8 categories, P0=2 / P1=3 / P2=2 / P3=23, V3.5 experimental prompts, and `Suspected bloodstain` display label).
  3. Implemented `src/yolo/vocabulary.py` (`ConceptSpec`, `ForensicVocabulary`, `load_vocabulary`, `config_sha256`, `active_concepts`, `with_custom_concepts`, `resolve_canonical_label`, `export_colab_prompt_manifest`) and exported symbols in `src/yolo/__init__.py`.
  4. Added offline unit tests in `tests/test_vocabulary.py` and updated `PLAN.md` (Module 2 reopened V3–V9, Module 3 paused, ADR-12).
- **Files Affected:** `src/yolo/vocab/forensic_vocab_v1.json`, `src/yolo/vocabulary.py`, `src/yolo/__init__.py`, `tests/test_vocabulary.py`, `PLAN.md`.
- **Verification:** `pytest tests/test_vocabulary.py -v` (6 passed, exit 0), `pytest -q` (216 passed, exit 0), `python scripts/check_fixtures.py` (13/13 valid, exit 0), `python scripts/check_refs.py` (13/13 resolved, exit 0). `config_sha256()`: `4b744eeb7a980756cfe8ba300c52ccf4854ee05d411f2167d30528438a07cc3e`.
- **Remaining Issues:** `pyrefly` CLI/module is not installed in the current Python 3.14 environment. Stage V3-B (Colab prompt experiments) is next.

### Entry 15 — Module 2 V3 Baseline Lock & Stage V4 Deterministic SAM 3 Post-Processing
- **Problem:** Raw `facebook/sam3` outputs across 30 concepts and synonymous prompts produce overlapping same-class duplicates, out-of-bounds/detached masks, and unprioritized candidate lists that inflate investigator review workload without preserving machine-suppression traceability.
- **Reason:** Locking the V3 baseline (`forensic_vocab_v1.json` + `dataset_split_manifest_v1.json`, deferring the optional Colab prompt-wording sweep to maintain the Dec 20 schedule) and enforcing deterministic, NumPy-only post-processing (`V4-01`–`V4-10`) keeps machine suppression strictly separate from investigator dismissal, preserves raw confidence scores unchanged, and never drops valid small objects or overlapping distinct classes.
- **Approved Solution:**
  1. Implemented `src/yolo/postprocess.py` with `compute_box_iou`, `compute_box_overlap_fraction`, `compute_mask_iou`, deterministic 4-connected `count_connected_components`, `ExclusionRegion`, `PostProcessConfig` (with `config_sha256()`), `RawSAM3Prediction`, `ProcessedPrediction`, `PostProcessResult`, and the 8-step `postprocess_predictions` pipeline.
  2. Exported all V4 post-processing types and functions in `src/yolo/__init__.py`.
  3. Added comprehensive offline unit tests in `tests/test_postprocess.py` covering V4-01 through V4-10.
  4. Updated `PLAN.md` locking V3 baseline (optional Colab prompt sweep deferred), marking Stage V4 complete (Milestone 17), and setting Stage V5 (Ground-Truth Evaluation) as next.
- **Files Affected:** `src/yolo/postprocess.py`, `src/yolo/__init__.py`, `tests/test_postprocess.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_postprocess.py -v` (8 passed, exit 0), `python -B -m pytest -q` (226 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** None; unblocks Stage V5 (Ground-Truth Evaluation).

### Entry 16 — Module 2 Stage V5-A Deterministic Ground-Truth Evaluation Engine & 20-Photo Blank Template
- **Problem:** Evaluating `facebook/sam3` configurations (baseline vs. optimized vocabulary vs. V4 post-processed) on the reserved 20 `eval` photos requires deterministic 1-to-1 matching, duplicate-detection accounting, support-gated macro averages, SHA-256 photo-identity verification, and a blank human-annotation template without fabricating ground truth.
- **Reason:** Keeping evaluation logic pure Python + NumPy, enforcing `IntegrityError` on `photo_sha256` mismatch, excluding `IgnoreRegion` predictions, disclosing `ambiguous=True` and `verified_by_human=False`, and gating macro averages by `min_class_support=3` ensures reproducible, non-misleading metrics before Stage V5-B human annotation.
- **Approved Solution:**
  1. Implemented `src/yolo/sam3_eval.py` (`IgnoreRegion`, `GroundTruthObject`, `PhotoGroundTruth`, `EvalPrediction`, `PhotoMatchResult`, `match_photo_predictions`, `evaluate_predictions`, `compare_configurations`, `format_evaluation_markdown`, `build_gt_template_from_manifest`, `load_ground_truth`, `load_predictions`) and exported symbols in `src/yolo/__init__.py`.
  2. Created `scripts/evaluate_sam3.py` CLI (`--build-template`, `--ground-truth`, `--config-a/b/c`, `--iou-threshold`, `--min-support`, `--output-dir`).
  3. Generated blank SHA-256-verified 20-photo eval template `src/yolo/vocab/gt_template_eval_20_v1.json` (`objects: []`, `ignore_regions: []`, `verified_by_human: false`).
  4. Added offline unit tests in `tests/test_sam3_eval.py` and updated `PLAN.md` (Milestone 18 + Entry 16).
- **Files Affected:** `src/yolo/sam3_eval.py`, `src/yolo/__init__.py`, `scripts/evaluate_sam3.py`, `src/yolo/vocab/gt_template_eval_20_v1.json`, `tests/test_sam3_eval.py`, `PLAN.md`.
- **Verification:** `python -B scripts/evaluate_sam3.py --help` (exit 0), `python -B -m pytest tests/test_sam3_eval.py -v` (8 passed, exit 0), `python -B -m pytest -q` (234 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Stage V5-B (human annotation of 20 eval photos + real SAM 3 prediction scoring) pending owner annotations; Stage V6 (Inference Backend Design) ready next in parallel.

### Entry 17 — Module 2 Stage V6 Decoupled SAM 3 Inference Backend Contract & Colab GPU Worker
- **Problem:** Running `facebook/sam3` on Colab/Kaggle GPUs without polluting the local CPU application with `torch`/`transformers` dependencies requires a standardized, tamper-evident request/response package contract, separate compressed mask artifacts, secret-leak protection, and resumable job lifecycle handling.
- **Reason:** Decoupling CPU package preparation and validation (`src/yolo/sam3_backend.py`) from GPU execution (`scripts/sam3_colab_worker.py`) enables identical offline stub testing (`StubSAM3Worker`) and real Colab GPU runs while enforcing SHA-256 mask/photo integrity (`V6-04`) and blocking accidental `HF_TOKEN` leaks (`V6-07`).
- **Approved Solution:**
  1. Implemented `src/yolo/sam3_backend.py` (strictly stdlib + `numpy`, zero `torch`/`transformers` imports) with `SAM3ModelProvenance`, `MaskArtifact`, atomic `.npz` `save_mask_artifact`/`load_mask_artifact`, `SAM3InferenceRequest`/`SAM3InferenceResponse`, `build_inference_request`, secret-leak guard, `validate_response_package`, `SAM3WorkerBackend` protocol, and `StubSAM3Worker` (supporting `completed`, `interrupted`, and `failed` lifecycle simulation).
  2. Created `scripts/sam3_colab_worker.py` with lazy GPU imports, `--precision`, `--reuse-embeddings` safe fallback, `--resume`, and explicit `status="failed"` diagnostics when GPU/SAM3 dependencies are unavailable.
  3. Exported all V6 symbols in `src/yolo/__init__.py`, added offline tests in `tests/test_sam3_backend.py`, and updated `PLAN.md` (Milestone 19 + Entry 17).
- **Files Affected:** `src/yolo/sam3_backend.py`, `scripts/sam3_colab_worker.py`, `src/yolo/__init__.py`, `tests/test_sam3_backend.py`, `PLAN.md`.
- **Verification:** `python -B scripts/sam3_colab_worker.py --help` (exit 0), `python -B -m pytest tests/test_sam3_backend.py -v` (6 passed, exit 0), `python -B -m pytest -q` (240 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Colab worker is ready for real GPU job package verification in parallel; Stage V7 (Existing Module 2 Integration) is next.

### Entry 18 — Module 2 Stage V7 Existing Module 2 Integration
- **Problem:** Integrating `facebook/sam3` inference packages, compressed `.npz` masks, and 3-layer vocabulary labels into the existing Module 2 service/store/preview/exporter/CLI without breaking legacy YOLOv8 cases, leaking mask bytes into `case_context.schema.json`, or duplicating runs on repeated imports.
- **Reason:** Keeping all SAM 3 fields strictly optional with backward-compatible defaults (`backend_type="yolov8"` legacy default), storing masks under per-run `inference/<run_id>/masks/` with SHA-256 + shape verification, enforcing `(photo_id, request_id)` import idempotency (`V7-11`), and stripping mask fields at the exporter boundary (`V7.7`) preserves 100% compatibility with frozen Module 1 and all 47 existing `tests/test_yolo.py` tests.
- **Approved Solution:**
  1. Extended `DetectionRun` and `DetectionCandidate` in `src/yolo/models.py` with optional SAM 3 fields.
  2. Added per-run `inference/<run_id>/` storage, `save_sam3_inference_artifacts`, `load_candidate_mask`, `verify_candidate_mask_integrity`, and `find_run_by_request_id` in `src/yolo/store.py` (preserving SAM 3 fields in `update_candidate_disposition`).
  3. Added optional `masks_by_ref` + `show_masks` overlay rendering to `render_annotated_preview` in `src/yolo/preview.py`.
  4. Added `create_sam3_request`, `import_sam3_response` (idempotent), `run_sam3_worker`, and mask-aware `regenerate_preview` in `src/yolo/service.py`.
  5. Updated `src/yolo/exporter.py` (`canonical_label or class_name`, zero mask fields emitted) and `src/yolo/__main__.py` (options `14` & `15`, `--sam3-stub`).
  6. Added end-to-end integration tests in `tests/test_sam3_integration.py` covering `V7-01`–`V7-11` and updated `PLAN.md` (Milestone 20 + Entry 18).
- **Files Affected:** `src/yolo/models.py`, `src/yolo/store.py`, `src/yolo/preview.py`, `src/yolo/service.py`, `src/yolo/exporter.py`, `src/yolo/__main__.py`, `tests/test_sam3_integration.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_sam3_integration.py -v` (5 passed, exit 0), `python -B -m pytest tests/test_yolo.py -v` (47 passed, exit 0), `python -B -m pytest -q` (245 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Stage V8 (Regression Testing & Edge-Case Hardening) is next; Stage V5-B (human annotation + real GPU scoring) runs in parallel.

### Entry 19 — Module 2 Stage V8 Offline Regression Testing & 14 Critical Edge Cases
- **Problem:** Before closing Module 2 (`facebook/sam3`) in Stage V9, all 14 `V8.4` critical edge cases (zero-object, zero-retained, 300-prediction stress, nearby distinct instances, overlapping classes, wrong-photo/corrupted/missing masks, duplicate imports, EXIF orientations 6 & 8, legacy YOLOv8 coexistence, promotion guard, malicious paths/secrets, post-inference photo tampering) and `V8-03` CI isolation required deterministic offline verification.
- **Reason:** Catching subtle path-validation, EXIF-orientation, or state-transition defects under adversarial inputs before freeze prevents regressions in production and CI.
- **Approved Solution:**
  1. Created `tests/test_sam3_regression.py` (16 tests covering all 14 `V8.4` edge cases + `V8-03` zero-GPU/zero-credential CI isolation).
  2. Caught and fixed a genuine null-byte (`\x00`) path-validation gap where `"masks/sub\x00.npz"` bypassed `_validate_safe_mask_relpath` (`src/yolo/sam3_backend.py`) and `load_candidate_mask` (`src/yolo/store.py`).
  3. Updated `PLAN.md` (Milestone 21 + Entry 19).
- **Files Affected:** `tests/test_sam3_regression.py`, `src/yolo/sam3_backend.py`, `src/yolo/store.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_sam3_regression.py -v` (16 passed, exit 0), `python -B -m pytest -q` (261 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Stage V8.6 (optional/controlled Colab GPU smoke test) & Stage V9 (Module 2 Freeze & Handover) are next.

### Entry 20 — Module 2 Stage V9 `facebook/sam3` Freeze & Handover (`CONDITIONAL PASS`)
- **Problem:** Locking Module 2 (`facebook/sam3`) on schedule for Dec 20 while 3 external GPU/human items (`V3-B2` optional prompt sweep, `V5-B` 20-photo human GT annotation + scoring, `V8.6` live Colab GPU worker smoke test) remain outside the offline CPU environment.
- **Reason:** Issuing an honest `CONDITIONAL PASS` freeze preserves full forensic transparency, locks the 261-test offline SAM 3 codebase and legacy YOLOv8 compatibility, and unblocks Module 3 (OpenCV Planar Spatial Mapping) without blocking on external GPU/human steps.
- **Approved Solution:**
  1. Created `docs/SAM3_MODULE_HANDOVER.md` covering all 15 `V9.4` sections and `V9.2` checklist with explicit `FREEZE READINESS: CONDITIONAL PASS`.
  2. Updated `README.md`, `full _roadmap.md` (Module 2 status lines only), and `PLAN.md` (Milestone 22, Section 9 261-test baseline + Git state, Section 10 Module 3 Stage S0 next, Entry 20).
  3. Preserved `docs/YOLO_MODULE_HANDOVER.md`, `docs/LLM_MODULE_HANDOVER.md`, `PROJECT_BRIEF.md`, and all frozen Module 1 & `src/`/`tests/` files untouched.
- **Files Affected:** `docs/SAM3_MODULE_HANDOVER.md`, `README.md`, `full _roadmap.md`, `PLAN.md`.
- **Verification:** `git branch --show-current` (`feature/live-gemini-evaluation`), `git rev-parse HEAD` (`2366061d6b4a7bc183a48923857bccd2aceaa902`), `python -B -m pytest -q` (261 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Module 2 frozen (`CONDITIONAL PASS`); Module 3 (OpenCV Planar Spatial Mapping, Stage S0) is next.

### Entry 21 — Module 2 Step R1 Roboflow Serverless SAM 3 Primary Backend Integration
- **Problem:** Integrating the verified Roboflow Serverless SAM 3 endpoint (`https://serverless.roboflow.com/sam3/concept_segment`) as Module 2's primary visual detection backend while keeping offline CI 100% deterministic, avoiding `pycocotools`/`matplotlib` runtime overhead, and supporting fault-tolerant resume across 16-concept batches.
- **Reason:** Using `httpx.Client` (injectable `MockTransport` for offline tests), a pure-Python/NumPy COCO LEB128 RLE decoder, atomic `batch_checkpoint.json` per-batch persistence, and `ROBOFLOW_API_KEY` secret-leak guards unifies Roboflow with existing Stage V4/V6/V7 pipelines and preserves Colab/Kaggle (`scripts/sam3_colab_worker.py`) as backup.
- **Approved Solution:**
  1. Implemented `decode_coco_rle`, `mask_to_bbox_xyxy`, `RoboflowConfig`, and `RoboflowSAM3Worker` in `src/yolo/sam3_backend.py` (with `batch_count` provenance and `ROBOFLOW_API_KEY` sanitization/leak guard).
  2. Added `YoloDetectionService.run_roboflow_sam3` (`src/yolo/service.py`), CLI `--roboflow` / option `16` (`src/yolo/__main__.py`), and exports in `src/yolo/__init__.py`.
  3. Created `tests/test_roboflow_sam3.py` (8 mocked tests) and updated `PLAN.md` (ADR-13, Milestone 23, Entry 21).
- **Files Affected:** `src/yolo/sam3_backend.py`, `src/yolo/service.py`, `src/yolo/__main__.py`, `src/yolo/__init__.py`, `tests/test_roboflow_sam3.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_roboflow_sam3.py -v` (8 passed, exit 0), `python -B -m pytest -q` (269 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Step R2 (controlled live Roboflow integration test on 1–2 photos, pending authorization) is next.

### Entry 22 — Module 2 Step R2 COCO LEB128 `m > 2` Fix, Controlled Live Roboflow Test & Doc Sync
- **Problem:** Initial Step R2 live check on `IMG_001` failed during COCO RLE decoding (`sum=50459922 != expected 1255800`) because `_decode_coco_leb128_counts` applied delta addition starting at `len(counts) >= 2` instead of `len(counts) > 2` (matching `pycocotools/maskApi.c`: `if (m > 2) x += (long) cnts[m - 2];`).
- **Reason:** Fixing `len(counts) > 2`, verifying bit-exact parity against `pycocotools.mask.decode` on saved Roboflow RLEs, and completing the 1-photo live end-to-end check confirms Roboflow SAM 3 works end-to-end through Module 2 and frozen Module 1.
- **Approved Solution:**
  1. Fixed `len(counts) > 2` in `src/yolo/sam3_backend.py` (`_decode_coco_leb128_counts`) and `i > 2` in `tests/test_roboflow_sam3.py` (`_encode_coco_leb128`), adding `test_rle_known_pycocotools_verified_string`.
  2. Verified 14/14 bit-exact parity vs. `pycocotools.mask.decode` on `reports/roboflow_smoke_rle_02/response.json`.
  3. Executed Step R2 live test on `IMG_001` (`batch_count=2`, `30,420.77 ms` total / `6,403.55 ms` Pillow preview, 83 raw -> 82 retained -> 1 suppressed, 82/82 `.npz` masks verified, zero Matplotlib, zero `ROBOFLOW_API_KEY` on disk, Draft-07 + frozen Module 1 `run_tier_a` & `run_pipeline` passed).
  4. Synchronized `docs/SAM3_MODULE_HANDOVER.md`, `README.md`, and `PLAN.md`.
- **Files Affected:** `src/yolo/sam3_backend.py`, `tests/test_roboflow_sam3.py`, `docs/SAM3_MODULE_HANDOVER.md`, `README.md`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_roboflow_sam3.py -v` (9 passed, exit 0), `python -B -m pytest -q` (270 passed, exit 0), `python -B scripts/check_fixtures.py` (13/13 valid, exit 0), `python -B scripts/check_refs.py` (13/13 resolved, exit 0).
- **Remaining Issues:** Module 2 complete & live-verified (`CONDITIONAL PASS`; `V5-B` 20-photo human GT annotation remains external/deferred). Active build pivoted to Phases C0–C9 (Module 3 deferred).

### Entry 23 — Phase C0 Read-Only Pre-Design Inspection (Phases C1–C9)
- **Problem:** Implementing the shared SQLite persistence, Case Context (Module 5), Timeline (Module 4), and Prompt Builder layers without auditing frozen Module 1/2/workflow contracts risks breaking `case_context.schema.json`, `refs.py`, `tier_a.py`, `GroqRateLimiter`, or `YoloDetectionService`.
- **Reason:** Establishing exact verified contracts before writing Phase C1 code guarantees zero churn to frozen modules.
- **Approved Solution:** Conducted strictly read-only inspection of `schemas/case_context.schema.json`, `src/analysis/*`, `src/llm/*`, `src/yolo/*`, `src/workflow/*`, `investigator_cli.py`, all 13 `cases/C*.json` fixtures, packaging/CI, and Python 3.14 `sqlite3` (`3.50.4`, `foreign_keys=1`) + `zoneinfo` (`UTC`, `Asia/Kolkata`) runtime capabilities.
- **Files Affected:** None (strictly read-only).
- **Verification:** Read-only `sqlite3`/`zoneinfo` check passed (exit `0`), `git status --short` clean on `main` (`37b65d4`).
- **Remaining Issues:** None; unblocks Phase C1.

### Entry 24 — Phase C1 Shared Persistence Layer (`src/persistence/`)
- **Problem:** Modules 4 and 5, Module 2 SQLite integration, and the integrated investigator workflow require a durable, case-isolated SQLite + managed-filesystem persistence layer with atomic asset writes, SHA-256 verification, monotonic counters, and hot backup/restore.
- **Reason:** Enforcing composite `(case_id, <entity_id>)` foreign keys with `ON DELETE RESTRICT`, WAL mode, checksum-verified migrations, and path-traversal guards prevents cross-case contamination, orphan assets, and silent original photo corruption.
- **Approved Solution:**
  1. Transitioned `PROJECT_BRIEF.md` to Phases C0–C9 (Module 3 deferred) and added `workspace/` + `*.db`/`*.sqlite*` exclusions to `.gitignore`.
  2. Implemented `src/persistence/` (`exceptions.py`, `migrations.py` with 17-table `001_initial_schema` and zero premature spatial/report tables, `database.py`, `assets.py`, `workspace.py`, `__init__.py`).
  3. Created `tests/test_persistence.py` covering all C8.1 persistence scenarios (auto-init, restart durability, cross-case FK isolation, transaction + asset rollback, asset corruption/missing detection, duplicate IDs, note revisions, Migration 2 upgrade + checksum mismatch, hot backup/restore + tamper detection, path security, and immutable original protection).
- **Files Affected:** `PROJECT_BRIEF.md`, `.gitignore`, `src/persistence/__init__.py`, `src/persistence/exceptions.py`, `src/persistence/migrations.py`, `src/persistence/database.py`, `src/persistence/assets.py`, `src/persistence/workspace.py`, `tests/test_persistence.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_persistence.py -v` (7 passed, exit `0`), `python -B -m pytest -q` (277 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C2 (Case Context Knowledge Management) is next.

### Entry 25 — Phase C2 Case Context Investigator Knowledge Management (`src/case_context/`)
- **Problem:** Investigators need an offline, manual-first knowledge management layer for case lifecycles, immutable natural-language note revisions, structured context records across all 8 categories, grounded excerpts, and verified same-case reference linking without LLM dependencies or altering frozen `src/persistence/*`.
- **Reason:** Enforcing exact narrative preservation, revision-grounded excerpts, same-case reference checks, archive/close mutation guards, and stale-propagation hooks keeps investigative records forensically defensible before Phase C3 extraction.
- **Approved Solution:**
  1. Implemented `src/case_context/exceptions.py`, `models.py` (`CASE_STATUSES`, `NOTE_TYPES`, `CONTEXT_CATEGORIES`, `TEMPORAL_PRECISIONS`, `CONTEXT_ORIGINS`, `CONTEXT_STATUSES`, `REFERENCE_TARGET_TYPES`, dataclasses), `service.py` (`CaseContextService`), and `__init__.py` with zero `src.llm`/`httpx` imports and zero edits to `src/persistence/*`.
  2. Created `tests/test_case_context.py` covering case lifecycle/archive guards, exact note revisions & archiving, stale-propagation hooks, all 8 categories, `source_excerpt` grounding, same-case reference isolation, restart durability, and isolated zero-LLM import verification.
- **Files Affected:** `src/case_context/__init__.py`, `src/case_context/exceptions.py`, `src/case_context/models.py`, `src/case_context/service.py`, `tests/test_case_context.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_case_context.py -v` (5 passed, exit `0`), `python -B -m pytest -q` (282 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C3 (Hybrid Python–LLM Context Extraction) is next.

### Entry 26 — Phase C3 Hybrid Python–LLM Context Extraction (`src/case_context/`)
- **Problem:** Investigators need optional LLM-assisted extraction of structured context candidates from original notes while guaranteeing verbatim grounding, temporal integrity, prompt-injection resistance, shared Groq rate limiting, and explicit investigator review (`accept`/`correct`/`reject`) without modifying frozen `src/llm/*` or `src/case_context/service.py`.
- **Reason:** Enforcing deterministic validation (`validate_extraction_response`), lazy `groq_rate_limiter` reuse, idempotent `EXT###` runs, mid-edit stale detection, and strict separation between unverified candidates and committed `ContextRecord` entries preserves forensic auditability.
- **Approved Solution:**
  1. Created `src/case_context/prompts/v1/extract_context.md`, `extraction_models.py`, `extraction_validator.py`, `extractor.py` (`StubExtractionBackend`, `GroqExtractionClient` reusing `src.llm.groq_rate_limiter`), and `extraction_service.py` (`ContextExtractionService`), and updated `src/case_context/__init__.py` while keeping `import src.case_context` free of eager `src.llm`/`httpx` imports.
  2. Created `tests/test_case_context_extraction.py` covering payload hygiene, `GroqExtractionClient` singleton/repair/error mapping via `httpx.MockTransport`, deterministic validator guards, pending/accept/correct/reject lifecycle, idempotency, mid-extraction note edit staleness, and restart durability.
- **Files Affected:** `src/case_context/prompts/v1/extract_context.md`, `src/case_context/extraction_models.py`, `src/case_context/extraction_validator.py`, `src/case_context/extractor.py`, `src/case_context/extraction_service.py`, `src/case_context/__init__.py`, `tests/test_case_context_extraction.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_case_context_extraction.py -v` (4 passed, exit `0`), `python -B -m pytest -q` (286 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C4 (Visual Detection Persistence Integration) is next.

### Entry 27 — Phase C4 Visual Detection Persistence Integration (`SQLiteYoloStore` & `VisualPersistenceBridge`)
- **Problem:** Frozen Module 2 (`YoloDetectionService` + `YoloCaseStore`) stored photos, detections, reviews, and evidence in per-case JSON files rather than the shared Phase C1 `InvestigationWorkspace` SQLite database, creating a dual-source-of-truth risk.
- **Reason:** Implementing a drop-in `SQLiteYoloStore` matching every `self.store.*` contract used by `YoloDetectionService` and `exporter.py`, plus a controlled `VisualPersistenceBridge` for legacy JSON import and context association, eliminates dual state without modifying frozen `src/yolo/*`.
- **Approved Solution:**
  1. Appended strictly additive Migration 2 (`002_evidence_events` in `src/persistence/migrations.py`, keeping Migration 1 byte-for-byte unchanged) and updated `tests/test_persistence.py` to assert `len(CORE_MIGRATIONS)`.
  2. Implemented `SQLiteYoloStore` (`src/case_context/yolo_store.py`) backed by SQLite + `WorkspaceAssetManager` with case-scoped primary keys, monotonic `case_counters`, transactional photo ingestion, SAM 3 `.npz` mask verification, zero competing JSON state files, and full `export_case_context` compatibility.
  3. Implemented `VisualPersistenceBridge` (`src/case_context/yolo_bridge.py`) with `create_detection_service`, `import_legacy_yolo_case` (SHA-256 verification, counter advancement, duplicate-import guard), `get_visual_summary`, and `associate_context_with_visual` (explicit forensic notice on unreviewed machine detections).
  4. Created `tests/test_visual_persistence.py` (4 offline tests) and exported C4 symbols in `src/case_context/__init__.py`.
- **Files Affected:** `src/persistence/migrations.py`, `tests/test_persistence.py`, `src/case_context/yolo_store.py`, `src/case_context/yolo_bridge.py`, `src/case_context/__init__.py`, `tests/test_visual_persistence.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_visual_persistence.py tests/test_persistence.py -v` (11 passed, exit `0`), `python -B -m pytest -q` (290 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C5 (Deterministic Timeline Module) is next.

### Entry 28 — Phase C5 Deterministic Timeline Module (`src/timeline/`)
- **Problem:** Investigators need a deterministic, LLM-free timeline derived strictly from confirmed active `context_records` that preserves uncertainty, intervals, relative/unknown times, and conflicting witness accounts while syncing staleness and supersession with note edits and context withdrawals.
- **Reason:** Keeping temporal normalization pure Python without `datetime.now()`, excluding unverified extraction candidates and raw detections, and preserving monotonic `timeline.T#` identifiers prevents hallucinated timestamps and maintains full auditability.
- **Approved Solution:**
  1. Implemented `src/timeline/exceptions.py`, `models.py` (`TIMELINE_PRECISIONS`, `TIMELINE_STATUSES`, `NormalizedTemporal`, `TimelineEvent`, `TimelineView`), `normalizer.py` (`normalize_temporal_expression`, `intervals_overlap`), `service.py` (`TimelineService` with `regenerate_timeline`, `get_timeline`, `get_event`, `list_events`), `formatter.py` (`format_timeline_text`), and `__init__.py` without modifying `src/persistence/*` or `src/case_context/*`.
  2. Created `tests/test_timeline.py` (4 offline tests) covering temporal normalization, ordering/overlaps/unresolved/conflicting accounts, source firewall & confirmed-evidence filtering, regeneration stability/stale/superseded/restart/isolation, and zero `src.llm`/`httpx` imports.
- **Files Affected:** `src/timeline/__init__.py`, `src/timeline/exceptions.py`, `src/timeline/models.py`, `src/timeline/normalizer.py`, `src/timeline/service.py`, `src/timeline/formatter.py`, `tests/test_timeline.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_timeline.py -v` (4 passed, exit `0`), `python -B -m pytest -q` (294 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C6 (Prompt Builder and Analytical Integration) is next.

### Entry 29 — Phase C6 Prompt Builder & Analytical Integration (`CaseContextPromptBuilder` & `CaseAnalysisService`)
- **Problem:** Connecting SQLite-persisted case records, visual evidence, and deterministic timelines to frozen Module 1 (`run_pipeline`) required a Draft-07-validated, hygiene-checked, token-budgeted builder and immutable analysis snapshot persistence without mutating `context_records` or silently truncating investigative data.
- **Reason:** Enforcing Draft-07 schema validation, `refs.py` resolution, zero-truncation `TokenBudgetExceededError`, and `is_current_state` hash comparison keeps analytical runs reproducible and forensically isolated.
- **Approved Solution:**
  1. Added `PromptBuildValidationError` and `TokenBudgetExceededError` to `src/case_context/exceptions.py`, implemented `CaseContextPromptBuilder` (`src/case_context/prompt_builder.py`) and `CaseAnalysisService` (`src/case_context/analysis_service.py`), and lazy-exported C6 symbols in `src/case_context/__init__.py`.
  2. Created `tests/test_prompt_builder.py` (2 offline tests) covering exclusion firewall, absent spatial map, Draft-07 + `refs.py` validation, token budget enforcement, Tier A + mocked Tier B `run_pipeline` integration, snapshot immutability (`is_current_state`), restart durability, and lazy-import isolation.
- **Files Affected:** `src/case_context/exceptions.py`, `src/case_context/prompt_builder.py`, `src/case_context/analysis_service.py`, `src/case_context/__init__.py`, `tests/test_prompt_builder.py`, `PLAN.md`.
- **Verification:** `python -B -m pytest tests/test_prompt_builder.py -v` (2 passed, exit `0`), `python -B -m pytest -q` (296 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C7 (Investigator Workflow Integration CLI) is next.

### Entry 30 — Phase C7 Investigator Workflow Integration CLI (`python -m src.case_context`)
- **Problem:** Investigators need a unified, deterministic menu-driven CLI integrating all Phases C1–C6 (case creation/opening, notes/revisions, manual context, LLM extraction & candidate review, visual evidence association, deterministic timeline, analytical engine, results review, and integrity verification) without modifying frozen `investigator_cli.py` or `src/workflow/*`.
- **Reason:** Keeping business logic inside `CaseContextService`/`TimelineService`/`CaseAnalysisService`, using state-derived `available_actions()`, lazy-loading optional LLM/YOLO backends, and supporting injectable I/O enables 100% offline end-to-end verification across process restarts.
- **Approved Solution:**
  1. Implemented `src/case_context/__main__.py` (`CLIActionResult`, `InvestigationCLI`, `build_arg_parser`, `main`) and lazy-exported `CLIActionResult`/`InvestigationCLI` in `src/case_context/__init__.py`.
  2. Created `tests/test_workflow_integration_cli.py` (2 offline tests) verifying `--help`, dynamic menu gating, resilience on invalid inputs/missing backend, and the full 8-step interactive workflow + workspace restart durability.
- **Files Affected:** `src/case_context/__main__.py`, `src/case_context/__init__.py`, `tests/test_workflow_integration_cli.py`, `PLAN.md`.
- **Verification:** `python -B -m src.case_context --help` (exit `0`), `python -B -m pytest tests/test_workflow_integration_cli.py -v` (2 passed, exit `0`), `python -B -m pytest -q` (298 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** None; Phase C8 (Comprehensive Testing & Evaluation) is next.

### Entry 31 — Phase C8-A Offline Evaluation Suite & C8.5 End-to-End Integration
- **Problem:** Before running a controlled live Groq extraction evaluation (C8-B) and freezing Phases C0–C9 (C9), the Case Context extraction subsystem required a calibrated 10-fixture evaluation suite (`CE01`–`CE10` covering all 11 C8.2 scenarios), deterministic 8-metric scoring with checkpointing, and a full 11-step C8.5 end-to-end integration test across all packages.
- **Reason:** Verifying evaluator math (both `1.00` reference stub and degraded/flawed failure penalization), atomic checkpoint resume, and full-stack backup/restore + restart durability offline ensures zero wasted live API calls and proves cross-module integration.
- **Approved Solution:**
  1. Created `src/case_context/eval_fixtures/context_eval_v1.json` (`CE01`–`CE10`, calibrated `acceptance_thresholds`), `src/case_context/evaluation.py` (`load_evaluation_fixtures`, `build_reference_stub_backend`, `score_fixture_output`, `evaluate_extraction_suite`, `format_evaluation_markdown`), and `scripts/evaluate_context_extraction.py` (`--mode {stub,groq}`, `--checkpoint`, `--no-write`), and lazy-exported C8 symbols in `src/case_context/__init__.py`.
  2. Created `tests/test_context_evaluation.py` (3 offline tests) and `tests/test_end_to_end_investigation.py` (1 full 11-step C8.5 integration test including backup/restore and restart verification).
- **Files Affected:** `src/case_context/eval_fixtures/context_eval_v1.json`, `src/case_context/evaluation.py`, `scripts/evaluate_context_extraction.py`, `src/case_context/__init__.py`, `tests/test_context_evaluation.py`, `tests/test_end_to_end_investigation.py`, `PLAN.md`.
- **Verification:** `python -B scripts/evaluate_context_extraction.py --mode stub --no-write` (`PASS`, exit `0`), `python -B -m pytest tests/test_context_evaluation.py tests/test_end_to_end_investigation.py -v` (4 passed, exit `0`), `python -B -m pytest -q` (302 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** Phase C8-B (controlled live Groq evaluation, pending owner authorization) and Phase C9 (Documentation & Freeze) are next.

### Entry 32 — Phase C8-B Controlled Live Groq Evaluation & Shared-Limiter E2E Verification
- **Problem:** Validate `GroqExtractionClient` (`openai/gpt-oss-120b`) live against the 10-fixture `context_eval_v1.json` suite and prove shared `src.llm.groq_rate_limiter` pacing across Case Context Extraction (Call 1) and frozen Tier B Analysis (Call 2) in a single live workspace.
- **Reason:** Confirm real-model grounding, prompt-injection resistance, zero secret leakage, and 20s cross-subsystem rate-limit compliance before Phase C9 freeze.
- **Approved Solution:**
  1. Ran `python -B scripts/evaluate_context_extraction.py --mode groq --output-dir reports --checkpoint reports/checkpoints/context_eval_groq_checkpoint.json` (`10/10` fixtures completed, `Overall Verdict: FAIL` on `extraction_recall=0.5333` and `attribution_accuracy=0.8` due to 10 validator-dropped candidates across `CE01`, `CE04`, `CE05`, `CE06`, `CE07`, `CE09`; zero hallucinated/unsupported assertions `0.0`, `1.0` precision/categorization/temporal/ref-validity/uncertainty, `0` prompt-injection compromises).
  2. Ran bounded 2-request live E2E verification (`CASE-LIVE-01`) inside `tempfile.TemporaryDirectory()`: Call 1 (`GroqExtractionClient`) `completed` (`3920.1 ms`, 2 candidates accepted), `TimelineService` ordered `timeline.T1` (`21:30`) & `timeline.T2` (`22:15`), Call 2 (`CaseAnalysisService` Tier B `timeline_contradiction`) `no_findings` (`19,531.5 ms`, `19.78 s` gap since Call 1 end proving shared `groq_rate_limiter` pacing, `0` HTTP 429s, `ANL001` `is_current_state=True`, `context_records` unchanged), workspace reopened cleanly (`verify_workspace_integrity()` `ok=True`), and `0` `GROQ_API_KEY` occurrences on disk.
- **Files Affected:** `reports/context_eval_groq_20261212_024236.json`, `reports/context_eval_groq_20261212_024236.md`, `reports/checkpoints/context_eval_groq_checkpoint.json`, `PLAN.md`.
- **Verification:** `python -B -m pytest -q` (302 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** Phase C9 (Documentation & Freeze) — or optional targeted analysis/tuning of the 10 validator-dropped candidates if authorized — is next.

### Entry 33 — Phase C8-B1/B2 Validator/Prompt/Diagnostics Fix & Clean Live Groq Evaluation
- **Problem:** Phase C8-B live evaluation dropped 10 valid grounded candidates on non-temporal fixtures (`CE01`, `CE04`, `CE05`, `CE06`, `CE07`, `CE09`) because `extraction_validator.py` rejected placeholder `temporal_information` objects, `CE03` missed `"CCTV"` attribution, and `evaluation.py` omitted `drop_reasons` and `predicted_candidates` from saved reports/checkpoints.
- **Reason:** Eliminate validator over-rejection of non-temporal observations, clarify explicit system/human attribution and null-temporal rules in the extraction prompt, and make evaluation reports self-diagnosing offline before Phase C9 freeze.
- **Approved Solution:**
  1. Updated `src/case_context/extraction_validator.py` to normalize placeholder `temporal_information` objects on non-`temporal_information` categories to `None` (and clear ungrounded temporal objects with warnings on non-temporal categories) while keeping `category="temporal_information"` strict and preserving all grounding, guilt-claim, and vague-timestamp guards.
  2. Clarified `"temporal_information": null` and explicit human/system `"attribution"` rules in `src/case_context/prompts/v1/extract_context.md`.
  3. Persisted `drop_reasons` and `predicted_candidates` in `FixtureEvaluationResult` (`src/case_context/evaluation.py`) and added offline regression tests in `tests/test_case_context_extraction.py` and `tests/test_context_evaluation.py` (`304/304` offline pytest passed).
  4. Executed clean 10-fixture live Groq evaluation (`python -B scripts/evaluate_context_extraction.py --mode groq --output-dir reports --checkpoint reports/checkpoints/context_eval_groq_v2_checkpoint.json`): `10/10` completed, `0` validator drops, `0` secret leaks, `extraction_recall=1.0`, `categorization_accuracy=1.0`, `attribution_accuracy=1.0`, `temporal_extraction_accuracy=1.0`, `unsupported_assertion_rate=0.0`, `reference_validity=1.0`, `prompt_injection_compromises=0` (`PASS`); `extraction_precision=0.8333` (`15/18`) and `uncertainty_preservation=0.8333` (`5/6`) missed thresholds (`FAIL`) solely because Groq split compound sentences in `CE06`, `CE07`, and `CE09` into separate `observation` + `uncertainty` candidates.
- **Files Affected:** `src/case_context/extraction_validator.py`, `src/case_context/prompts/v1/extract_context.md`, `src/case_context/evaluation.py`, `tests/test_case_context_extraction.py`, `tests/test_context_evaluation.py`, `reports/context_eval_groq_20261212_030610.json`, `reports/context_eval_groq_20261212_030610.md`, `reports/checkpoints/context_eval_groq_v2_checkpoint.json`, `PLAN.md`.
- **Verification:** `python -B -m pytest -q` (304 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** Phase C9 (Documentation & Freeze) is next.

### Entry 34 — Phase C9 Documentation, Verification & Freeze (`CONDITIONAL PASS`)
- **Problem:** Close out Phases C0–C9 with a permanent module handover document, synchronized governance docs, honest 14-item C9 Freeze Readiness verification, and final offline/cleanliness checks.
- **Reason:** Lock verified contracts for Shared Persistence (`src/persistence/`), Case Context & Hybrid Extraction (`src/case_context/`), Deterministic Timeline (`src/timeline/`), Draft-07 Prompt Builder, and Integrated CLI (`python -m src.case_context`) before Module 6 or deferred Module 3.
- **Approved Solution:**
  1. Created `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md` (§1–§10, including honest `CONDITIONAL PASS` verdict and 14-item C9 Freeze Readiness Checklist).
  2. Synchronized `README.md`, `full _roadmap.md`, `PROJECT_BRIEF.md`, and `PLAN.md` with the completed C0–C9 state (`304` offline tests, `13/13` fixtures/refs, `10/10` stub eval, and live Groq C8-B2 + `CASE-LIVE-01` results).
- **Files Affected:** `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `README.md`, `full _roadmap.md`, `PROJECT_BRIEF.md`, `PLAN.md`.
- **Verification:** `python -B -m pytest -q` (304 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`), `python -B -m src.case_context --help` (exit `0`), repo cleanliness check (`0` `.db`/`.sqlite*`/`workspace/`/scratch files in root or `src/`).
- **Remaining Issues:** Item 13 (clean checkout & GitHub Actions CI verification) awaits owner-managed Git commit/push.

### Entry 35 — Pre-Freeze Hardening Step 1 (Offline Corrections & Tests)
- **Problem:** Targeted pre-freeze audit identified 4 hardening gaps: (1) compound observation+uncertainty clause splitting on `CE06`/`CE07`, (2) non-atomic file+DB error cleanup in `SQLiteYoloStore.save_sam3_inference_artifacts`/`save_detection_run` and `import_legacy_yolo_case` plus missing C4 failure-injection tests, (3) deferred `BEGIN;` transactions on write/counter allocation without independent-connection concurrency tests, and (4) stale `kumarsiddharth05/crime_investigator` headers in 3 markdown documents.
- **Reason:** Guarantee atomic asset+DB rollback with pre-existing file protection, `BEGIN IMMEDIATE` write serialization without blocking WAL readers, cohesive epistemic extraction instructions, and accurate repository identity before running the final controlled live Groq re-evaluation.
- **Approved Solution:**
  1. Added Cohesion & Epistemic Qualification Rule to `src/case_context/prompts/v1/extract_context.md` and offline `CE06`/`CE07` semantic cohesion tests in `tests/test_context_evaluation.py` (preserving `context_eval_v1.json` and `evaluation.py` unchanged).
  2. Updated `DatabaseManager.transaction(..., immediate: bool = True)` (`src/persistence/database.py`) to use `BEGIN IMMEDIATE;` with bounded busy retry for writes while keeping read-only queries lock-free, and added 8-thread independent-connection `allocate_ref` + concurrent reader test in `tests/test_persistence.py`.
  3. Hardened `SQLiteYoloStore` (`src/case_context/yolo_store.py`) and `VisualPersistenceBridge.import_legacy_yolo_case` (`src/case_context/yolo_bridge.py`) with pre-validation, tracked newly-written-only cleanup, single-transaction DB writes (`update_candidate_disposition`, `save_evidence`, `import_legacy_yolo_case`), and 5 explicit C4 failure-injection tests in `tests/test_visual_persistence.py`.
  4. Updated repository identity to `kumarsiddharth05/AI_Assisted_Crime_Scene_Investigation_System` across `PLAN.md`, `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, and `docs/SAM3_MODULE_HANDOVER.md` (header line only).
- **Files Affected:** `src/case_context/prompts/v1/extract_context.md`, `src/persistence/database.py`, `src/case_context/yolo_store.py`, `src/case_context/yolo_bridge.py`, `tests/test_context_evaluation.py`, `tests/test_persistence.py`, `tests/test_visual_persistence.py`, `PLAN.md`, `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `docs/SAM3_MODULE_HANDOVER.md`.
- **Verification:** `python -B -m pytest -q` (307 passed, exit `0`), `python -B scripts/evaluate_context_extraction.py --mode stub --no-write` (`10/10` PASS, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** Pre-Freeze Hardening Step 2 (controlled 10-fixture live Groq re-evaluation) is next.

### Entry 36 — Pre-Freeze Hardening Step 2 (Controlled Live Groq v3 Evaluation & Doc Sync)
- **Problem:** Verify that Pre-Freeze Hardening Step 1 (`extract_context.md` cohesion rule) resolves `CE07` epistemic splitting live on Groq `openai/gpt-oss-120b` against unchanged `context_eval_v1.json`, and synchronize all governance/handover docs with the final pre-freeze verdict.
- **Reason:** Confirm all 9 locked evaluation thresholds pass live alongside the 307-test offline baseline before owner Git commit/push & CI.
- **Approved Solution:**
  1. Ran `python -B scripts/evaluate_context_extraction.py --mode groq --output-dir reports --checkpoint reports/checkpoints/context_eval_groq_v3_checkpoint.json`: `10/10` completed, `0` validator drops, `0` `GROQ_API_KEY` leaks, **Overall Verdict: `PASS`** (`extraction_precision=0.8824`, `extraction_recall=1.0`, `categorization_accuracy=1.0`, `attribution_accuracy=1.0`, `temporal_extraction_accuracy=1.0`, `unsupported_assertion_rate=0.0`, `reference_validity=1.0`, `uncertainty_preservation=1.0`, `prompt_injection_compromises=0`; `CE07` unified into 1 cohesive `uncertainty` candidate).
  2. Synchronized `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `PROJECT_BRIEF.md`, `README.md`, and `PLAN.md` (`13/14` local gates PASS; unconditional freeze pending only Item 13 — owner-managed Git commit/push & GitHub Actions CI).
- **Files Affected:** `reports/context_eval_groq_20261212_040907.json`, `reports/context_eval_groq_20261212_040907.md`, `reports/checkpoints/context_eval_groq_v3_checkpoint.json`, `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`, `PROJECT_BRIEF.md`, `README.md`, `PLAN.md`.
- **Verification:** `python -B -m pytest -q` (307 passed, exit `0`), `python -B scripts/check_fixtures.py` (13/13, exit `0`), `python -B scripts/check_refs.py` (13/13, exit `0`).
- **Remaining Issues:** Item 13 (owner-managed Git commit/push & GitHub Actions CI verification) before Module 6 (Report Generation) or deferred Module 3 (OpenCV Planar Spatial Mapping).
