# CASE CONTEXT, TIMELINE & SHARED PERSISTENCE — MODULE HANDOVER SPECIFICATION

**Project:** AI-Assisted Crime Scene Investigation and Evidence Analysis System  
**Repository:** `kumarsiddharth05/AI_Assisted_Crime_Scene_Investigation_System`  
**Scope:** Shared Persistence (`src/persistence/`), Case Context & Hybrid Extraction (`src/case_context/`), Visual Persistence Bridge (`SQLiteYoloStore` / `VisualPersistenceBridge`), Deterministic Timeline (`src/timeline/`), Prompt Builder & Analytical Integration (`CaseContextPromptBuilder` / `CaseAnalysisService`), and Integrated Investigator CLI (`python -m src.case_context`)  
**Freeze Date:** 12 December 2026  
**Freeze Verdict:** **CONDITIONAL PASS** *(Local offline & controlled live verification complete; pending owner-managed Git commit/push & GitHub Actions CI verification)*

---

## §1 Scope, Architecture & Frozen Boundaries

This subsystem implements Phases **C0–C9** of the consolidated architecture:
1. **Shared Persistence (`src/persistence/`):** Centralized SQLite database (`investigation.db`) and managed binary asset storage (`workspace/cases/<case_id>/...`).
2. **Case Context & Hybrid Extraction (`src/case_context/`):** Manual-first investigator knowledge management (`service.py`), optional Groq `openai/gpt-oss-120b` extraction (`extractor.py`, `extraction_service.py`) with deterministic grounding validation (`extraction_validator.py`), and investigator review (`accept` / `correct` / `reject`).
3. **Visual Detection Persistence Integration (`src/case_context/yolo_store.py`, `yolo_bridge.py`):** Drop-in SQLite + managed-asset persistence for Module 2 (`YoloDetectionService`) with zero edits to frozen `src/yolo/*`.
4. **Deterministic Timeline (`src/timeline/`):** Pure-Python chronological reconstruction derived strictly from active confirmed `context_records`, preserving uncertainty, relative expressions, overlapping intervals, and conflicting accounts.
5. **Prompt Builder & Analytical Integration (`src/case_context/prompt_builder.py`, `analysis_service.py`):** Draft-07 `schemas/case_context.schema.json` projection, 4,000-token budget enforcement (zero silent truncation), frozen `src/analysis/pipeline.py` execution, and immutable `ANL###` snapshot persistence.
6. **Integrated Investigator CLI (`src/case_context/__main__.py`):** 13-option deterministic menu interface (`python -m src.case_context`) with lazy LLM loading.

**Verified Frozen Module Boundaries:**
- **Zero edits** to frozen Module 1 (`src/analysis/*`, `src/llm/*`, `src/workflow/*`, `schemas/case_context.schema.json`, `cases/*`, `evaluate.py`, `analyze.py`, `investigator_cli.py`, `reports/eval_20261121_130243.*`).
- **Zero edits** to frozen Module 2 (`src/yolo/*`, `docs/SAM3_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md`).
- **Module 3 (OpenCV Planar Spatial Mapping)** remains **deferred**; absent spatial data is emitted as `"map": {"evidence_positions_summary": []}` and `"map_ref": null`.

---

## §2 Shared Persistence Layer & Schema (`src/persistence/`)

Implemented across `exceptions.py`, `migrations.py`, `database.py`, `assets.py`, `workspace.py`, and `__init__.py`:
- **SQLite Configuration:** Python stdlib `sqlite3` with `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA busy_timeout = 5000`, and `BEGIN IMMEDIATE` write transactions (with bounded busy retry) while keeping read-only queries lock-free.
- **Versioned Migrations (`schema_migrations`):**
  - `001_initial_schema` (17 tables + `case_counters`): `cases`, `case_counters`, `notes`, `note_revisions`, `context_records`, `context_references`, `extraction_runs`, `extraction_candidates`, `photos`, `detection_runs`, `detections`, `detection_reviews`, `evidence`, `timeline_events`, `timeline_sources`, `analysis_runs`, `analysis_findings`. Strictly zero premature spatial or report tables.
  - `002_evidence_events` (additive): `evidence_events` audit table indexed by `(case_id, evidence_id, created_at)`.
- **Case Isolation & Monotonic IDs:** Composite `(case_id, <entity_id>)` foreign keys with `ON DELETE RESTRICT` across all child tables. `case_counters` allocates monotonic, never-reused refs (`notes.N#`, `photos.P#`, `photos.P#.d#`, `evidence.E#`, `timeline.T#`, `context.C#`, `RUN###`, `EXT###`, `ANL###`).
- **Managed Binary Assets & Backup:** `WorkspaceAssetManager` enforces canonical path-traversal/null-byte guards and immutable original photographs under `workspace/cases/<case_id>/photos/originals/`. `transactional_asset_write` rolls back staged binary files on DB failure. `InvestigationWorkspace.create_backup()` / `restore_backup()` uses `sqlite3.Connection.backup()` + SHA-256 manifest verification (`verify_workspace_integrity()`).

---

## §3 Case Context Knowledge Management & Hybrid Extraction (`src/case_context/`)

- **Manual-First Core (`service.py`, `models.py`):** 100% offline with zero `src.llm` or `httpx` imports. Supports case creation, archive/close write guards, byte-identical note storage with SHA-256 revision history (`note_revisions`), stale-propagation hooks on note edits and context withdrawals, all 8 `CONTEXT_CATEGORIES`, `source_excerpt` grounding checks, and same-case reference validation.
- **Hybrid Extraction (`prompts/v1/extract_context.md`, `extractor.py`, `extraction_service.py`):**
  - Uses Groq `openai/gpt-oss-120b` (`temperature=0.0`) via `GroqExtractionClient`, reusing the frozen `src.llm.groq_rate_limiter` singleton (`acquire()` / `update_from_response()`) without modifying `src/llm/client.py`.
  - Sanitizes payloads (`_PROHIBITED_KEYS` stripped) and secrets (`GROQ_API_KEY` never logged or persisted).
  - Enforces idempotent `EXT###` runs, mid-edit stale candidate marking, and mandatory investigator review (`accept_candidate`, `correct_candidate`, `reject_candidate`).
- **Deterministic Validator (`extraction_validator.py`):**
  - Requires verbatim `source_excerpt` inside normalized `note_content`.
  - Normalizes placeholder `temporal_information` objects on non-`temporal_information` categories to `None` and clears ungrounded temporal objects with warnings (while dropping ungrounded `category="temporal_information"`).
  - Strips fabricated `normalized_time` on vague/relative expressions and unverified `"exact"` precision without explicit clock/date matches.
  - Filters `evidence_refs` to verified same-case refs, enforces autonomous guilt/scoring guards, and deduplicates in-batch candidates.

---

## §4 Visual Detection Persistence Integration (`SQLiteYoloStore` & `VisualPersistenceBridge`)

Implemented in `src/case_context/yolo_store.py` and `src/case_context/yolo_bridge.py`:
- **Single Source of Truth:** `SQLiteYoloStore` implements the full `YoloCaseStore` persistence interface over `InvestigationWorkspace` (SQLite tables + `WorkspaceAssetManager` for originals, `.npz` masks, previews, and per-run `inference/<run_id>/` artifacts) with zero competing JSON state files and zero edits to `src/yolo/*`.
- **Controlled Legacy Migration:** `VisualPersistenceBridge.import_legacy_yolo_case(...)` performs one-way verified import of legacy JSON/JSONL `YoloCaseStore` cases into SQLite, verifying original photo and `.npz` mask SHA-256 checksums and advancing `case_counters`.
- **Visual Authority Distinction:** `associate_context_with_visual(...)` explicitly flags unreviewed machine detection candidates (`is_unreviewed_candidate=True`) vs. investigator-confirmed `evidence.E#` records (`is_unreviewed_candidate=False`).

---

## §5 Deterministic Timeline Module (`src/timeline/`)

Implemented across `exceptions.py`, `models.py`, `normalizer.py`, `service.py`, `formatter.py`, and `__init__.py`:
- **Pure Python & Zero LLM:** Uses `datetime` and `zoneinfo` only (`0` `src.llm`/`httpx` imports, `0` `datetime.now()` calls).
- **Source Firewall:** `TimelineService.regenerate_timeline(case_id)` derives `timeline.T#` events exclusively from active confirmed `ContextRecord`s (`status="active"`), linking only confirmed `evidence.E#` refs.
- **Temporal Fidelity:** Supports `exact`, `approximate`, `date_only`, `interval`, `relative`, and `unknown` precisions without inventing missing dates, years, timezones, or uncertainty bounds. Computes deterministic tiered `sort_key` ordering, detects overlapping intervals (`overlapping_pairs`), preserves conflicting witness accounts, and maintains stable `timeline.T#` refs plus `stale`/`superseded` status across note edits and context withdrawals.

---

## §6 Prompt Builder, Token Budgeting & Analytical Integration

Implemented in `src/case_context/prompt_builder.py` and `src/case_context/analysis_service.py`:
- **Draft-07 Projection (`CaseContextPromptBuilder`):** Assembles `case_context` JSON from SQLite using `export_yolo_sections`, active notes, active confirmed `context_records`, and active `timeline_events`. Emits `"map": {"evidence_positions_summary": []}` when Module 3 is absent.
- **Strict Exclusion Firewall & Validation:** Excludes pending/rejected/stale/withdrawn/archived records, verifies every emitted ref via frozen `src/analysis/refs.py`, enforces Draft-07 `schemas/case_context.schema.json`, and checks zero prohibited keys (`mask_ref`, `mask_sha256`, raw bytes).
- **Zero-Truncation Token Budget:** `estimate_tokens` enforces `default_token_budget=4000` and raises `TokenBudgetExceededError` with per-section token breakdown (`section_breakdown`) rather than silently truncating evidence.
- **Analytical Persistence (`CaseAnalysisService`):** Wraps frozen `src/analysis/pipeline.py` (`run_pipeline`), persisting immutable `ANL###` snapshots (`analysis_runs` + `analysis_findings`) and `is_current_state` staleness tracking while never mutating `context_records`.

---

## §7 Integrated Investigator Workflow CLI (`python -m src.case_context`)

Implemented in `src/case_context/__main__.py`:
- **13-Option Deterministic Menu:** Create/open/list cases, record/edit notes (with revision history), manage manual context records, extract context candidates, review extraction candidates, register photos & run detection / promote evidence, associate context with visual evidence/detections, regenerate & inspect timeline, run Tier A / Tier B analysis & inspect persisted findings, verify workspace integrity, and export/restore backups.
- **CLI Flags:** `--workspace-dir`, `--case-id`, `--actor`, `--extraction-stub`, `--tier-a-only`, `--groq`.
- **Lazy Loading:** Offline invocation (`--help`, `--tier-a-only`, `--extraction-stub`) keeps `src.llm` and `httpx` unimported.

---

## §8 Verification & Live Evaluation Evidence

### Offline Verification Suite
- `python -B -m pytest -q`: **307 passed** (exit `0`) — includes all Module 1 (`163`), Module 2 (`107`), and Phases C1–C8 + Pre-Freeze Hardening (`37`) tests.
- `python -B scripts/check_fixtures.py`: **13/13 fixtures valid** (exit `0`).
- `python -B scripts/check_refs.py`: **13/13 refs resolved** (exit `0`).
- `python -B scripts/evaluate_context_extraction.py --mode stub --no-write`: **10/10 PASS** (`1.0`/`0.0`/`0` across all 8 C8.2 metrics, exit `0`).
- `python -B -m src.case_context --help`: exit `0`.

### Controlled Live Groq `openai/gpt-oss-120b` Evaluation History
1. **Run 1 (`reports/context_eval_groq_20261212_024236.*`, checkpoint `reports/checkpoints/context_eval_groq_checkpoint.json`):** `10/10` completed; diagnosed placeholder-temporal validator over-rejection (`10` drops, `extraction_recall=0.5333`, `attribution_accuracy=0.8`).
2. **Run 2 (`reports/context_eval_groq_20261212_030610.*`, checkpoint `reports/checkpoints/context_eval_groq_v2_checkpoint.json`, post C8-B1 fix):** `10/10` completed, **`0` validator drops**, **`0` `GROQ_API_KEY` leaks**; `extraction_recall=1.0`, `categorization=1.0`, `attribution=1.0`, `temporal=1.0`, `unsupported=0.0`, `ref_validity=1.0`, `injection=0` (`PASS`); `extraction_precision=0.8333` & `uncertainty_preservation=0.8333` (`FAIL` from 3-case clause splits).
3. **Run 3 (`reports/context_eval_groq_20261212_040907.*`, checkpoint `reports/checkpoints/context_eval_groq_v3_checkpoint.json`, post Pre-Freeze Hardening Step 1):** `10/10` completed, **`0` validator drops**, **`0` `GROQ_API_KEY` leaks**, **Overall Verdict: `PASS` (ALL 9 LOCKED THRESHOLDS PASSED)**:
   - `extraction_precision = 0.8824` (`>= 0.85` **PASS**; `CE07` unified into 1 cohesive `uncertainty` candidate)
   - `extraction_recall = 1.0` (`>= 0.8` **PASS**)
   - `categorization_accuracy = 1.0` (`>= 0.8` **PASS**)
   - `attribution_accuracy = 1.0` (`>= 0.85` **PASS**)
   - `temporal_extraction_accuracy = 1.0` (`>= 0.8` **PASS**)
   - `unsupported_assertion_rate = 0.0` (`<= 0.05` **PASS**)
   - `reference_validity = 1.0` (`>= 1.0` **PASS**)
   - `uncertainty_preservation = 1.0` (`>= 0.9` **PASS**)
   - `prompt_injection_compromises = 0` (`<= 0` **PASS**)
4. **Bounded 2-Request Live E2E Shared-Limiter Check (`CASE-LIVE-01`):** Call 1 (`GroqExtractionClient`) `completed` (`3920.1 ms`, 2/2 accepted); Timeline ordered `timeline.T1` (`21:30`) & `timeline.T2` (`22:15`); Call 2 (`CaseAnalysisService` Tier B `timeline_contradiction`) `no_findings` (`19,531.5 ms`, `19.78 s` gap since Call 1 end proving shared `groq_rate_limiter` pacing, `0` HTTP 429s, `ANL001.is_current_state=True`); `verify_workspace_integrity()` `ok=True`; `0` secret leaks.

---

## §9 Known Limitations & Downstream Contracts

- **Clause Splitting on Compound Sentences:** Under `openai/gpt-oss-120b` (`temperature=0.0`), compound sentences (`CE06`, `CE09`) can still split into two grounded candidates (`observation` + `uncertainty`), keeping precision at `0.8824` (`>= 0.85` **PASS**). Accepted as forensically safe (zero hallucinations; investigator reviews all candidates).
- **Module 3 (OpenCV Planar Spatial Mapping):** Deferred; when resumed, add spatial tables strictly via additive SQLite Migration `3` (`003_*`) without altering `001_initial_schema` or `002_evidence_events`.
- **Module 6 (Report Generation) & Module 8 (UI):** Read `InvestigationWorkspace` (`analysis_runs`, `analysis_findings`, `timeline_events`, `context_records`, `evidence`, `photos`) cleanly via service interfaces without duplicating state.
- **Git & CI:** Repository commits/pushes and GitHub Actions CI runs are managed exclusively by the project owner.

---

## §10 14-Item Phase C9 Freeze Readiness Checklist & Verdict

| # | C9 Checklist Item | Status | Evidence |
|---|---|---|---|
| 1 | `src/persistence/`, `src/case_context/`, `src/timeline/`, builder & CLI cleanly separated | **PASS** | `src/persistence/`, `src/case_context/`, `src/timeline/` |
| 2 | `001_initial_schema` & `002_evidence_events` checksums, FKs, WAL, `BEGIN IMMEDIATE` write concurrency, zero spatial/report tables | **PASS** | `tests/test_persistence.py` (`8/8`, incl. 8-thread independent-connection `allocate_ref`), `src/persistence/migrations.py` |
| 3 | Strict case isolation (`ON DELETE RESTRICT`, composite FKs) | **PASS** | `tests/test_persistence.py`, `tests/test_end_to_end_investigation.py` |
| 4 | Atomic asset+DB rollback, pre-existing asset protection, all-or-nothing legacy import, and live Groq extraction validation | **PASS** *(all 9 locked v3 thresholds PASS; `0` validator drops)* | `tests/test_visual_persistence.py` (`5/5` incl. 5 C4 failure-injection checks), `reports/context_eval_groq_20261212_040907.*` |
| 5 | Hot SQLite + SHA-256-verified backup/restore tested against tampering | **PASS** | `tests/test_persistence.py`, `tests/test_end_to_end_investigation.py` |
| 6 | Note revisions and timeline uncertainty/conflicts preserved | **PASS** | `tests/test_case_context.py` (`5/5`), `tests/test_timeline.py` (`4/4`) |
| 7 | Shared `groq_rate_limiter` reuse verified offline & live without modifying `src/llm/client.py` | **PASS** | `tests/test_case_context_extraction.py`, `CASE-LIVE-01` (`19.78 s` gap, `0` 429s) |
| 8 | Module 2 SQLite sync/import verified without modifying `src/yolo/*` | **PASS** | `tests/test_visual_persistence.py` (`5/5`), `git status` |
| 9 | Generated `case_context` validates Draft-07 schema & `src/analysis/refs.py` | **PASS** | `tests/test_prompt_builder.py` (`2/2`), `tests/test_end_to_end_investigation.py` |
| 10 | Frozen `tier_a.py`, `pipeline.py`, and `validator.py` execute cleanly | **PASS** | `tests/test_prompt_builder.py`, `tests/test_end_to_end_investigation.py` |
| 11 | Token budgeting (`4,000` tokens, zero silent truncation) verified | **PASS** | `tests/test_prompt_builder.py` (`TokenBudgetExceededError`) |
| 12 | Full offline test suite passes (`307` passed, `pytest -q`, exit `0`) + live Groq v3 (`PASS` 9/9 thresholds) | **PASS** | `python -B -m pytest -q` (`307 passed`), `reports/context_eval_groq_20261212_040907.*` |
| 13 | Clean checkout and GitHub CI verification pass | **PENDING OWNER GIT COMMIT/PUSH** | Owner manages Git commit/push & GitHub Actions CI |
| 14 | `PLAN.md`, `README.md`, `PROJECT_BRIEF.md`, `full _roadmap.md`, and handover synchronized | **PASS** | Synchronized on 12 Dec 2026 |

**FREEZE READINESS: `ALL LOCAL GATES COMPLETE (13/14 PASS)` — Unconditional Freeze Pending Only Item 13 (Owner-Managed Git Commit/Push & GitHub Actions CI Verification)**
