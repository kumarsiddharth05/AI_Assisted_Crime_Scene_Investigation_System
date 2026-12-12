# PROJECT BRIEF
# Shared Persistence, Case Context (Module 5), Timeline (Module 4) & Prompt Builder

**Project:** AI-Assisted Crime Scene Investigation and Evidence Analysis System  
**Active Build:** Phases C0–C9 — Shared SQLite + Managed-Filesystem Persistence, Case Context Knowledge Management, Timeline Construction & Prompt Builder  
**Document Type:** Active Engineering Specification  
**Status:** **ALL LOCAL GATES COMPLETE (`13/14` PASS — Live Groq v3 `PASS` 9/9 thresholds, `307/307` pytest; Unconditional Freeze Pending Only Item 13 — Owner Git Commit/Push & GitHub Actions CI)**  
**Date:** 12 December 2026  

> [!NOTE]
> **Governance & Frozen Modules:**
> - **Module 1 (LLM Analysis Module)** is permanently frozen (`docs/LLM_MODULE_HANDOVER.md`).
> - **Module 2 (`facebook/sam3` Roboflow primary + Colab backup; YOLOv8 legacy)** is complete & live-verified (`CONDITIONAL PASS`, `docs/SAM3_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md`).
> - **Module 3 (OpenCV Planar Spatial Mapping)** is **deferred** pending completion of Phases C0–C9.
> - `PROJECT_BRIEF.md` contains strictly the active specification for Phases C0–C9.

---

## 1. Scope & Objectives (Phases C0–C9)

1. **Phase C0 (Read-Only Pre-Design Inspection):** Verify `schemas/case_context.schema.json`, frozen Module 1 (`refs.py`, `tier_a.py`, `pipeline.py`, `validator.py`), `src/llm/client.py` (`GroqRateLimiter`), `src/yolo/` persistence/exporter interfaces, `src/workflow/` / `investigator_cli.py`, 13 fixtures, and `sqlite3`/`zoneinfo` runtime support. *(Complete)*
2. **Phase C1 (Shared Persistence Layer — `src/persistence/`):** SQLite (`investigation.db`, WAL mode, `PRAGMA foreign_keys = ON`, schema migrations with checksum verification, monotonic `case_counters`) + managed filesystem (`workspace/cases/<case_id>/...`, SHA-256 immutability, path-traversal guards, atomic writes, `sqlite3.Connection.backup()` + manifest-verified restore).
3. **Phase C2 (Case Context Knowledge Management — `src/case_context/`):** Versioned investigator notes (`notes`, `note_revisions`), structured context records (`context_records`), reference links (`context_references`), and extraction provenance (`extraction_runs`, `extraction_candidates`).
4. **Phase C3 (Context Extraction & Groq Rate-Limiter Reuse):** Structured extraction from notes reusing the frozen `groq_rate_limiter` singleton in `src/llm/client.py` without modifying frozen Module 1.
5. **Phase C4 (Module 2 SQLite Integration / Importer):** Controlled synchronization/import of Module 2 `YoloCaseStore` records into SQLite without modifying frozen `src/yolo/*`.
6. **Phase C5 (Timeline Construction — `src/timeline/`):** `timeline_events` & `timeline_sources` preserving approximate times, uncertainty (`temporal_precision`), and conflicting accounts without silent overwriting.
7. **Phase C6 (Case Context Builder & Token Budgeting):** Assemble `case_context` JSON strictly conforming to `schemas/case_context.schema.json` (with absent spatial map emitted as `{"evidence_positions_summary": []}`), token-budget management, and `refs.py`/`tier_a.py`/`pipeline.py` compatibility.
8. **Phase C7 (Integrated Investigator Workflow CLI):** Unified menu CLI composing `src/persistence/`, `src/case_context/`, `src/timeline/`, Module 2, and frozen `src/workflow/` without modifying frozen `src/workflow/` or `investigator_cli.py`.
9. **Phase C8 (Offline Regression & Integration Verification):** Comprehensive offline tests covering persistence, case context, timeline, prompt builder, and end-to-end workflows.
10. **Phase C9 (Freeze & Handover):** Finalize documentation, verify 14-item freeze checklist, and prepare handover.

---

## 2. Verified C0 Compatibility Constraints (Non-Negotiable)

1. **Zero Modifications to Frozen Modules:** Never edit `schemas/case_context.schema.json`, `cases/*`, `src/analysis/*`, `src/llm/*`, `src/workflow/*`, `src/yolo/*`, `evaluate.py`, `analyze.py`, or `investigator_cli.py`.
2. **Schema & Reference Compatibility:** All exported `case_context` payloads must validate against Draft-07 `schemas/case_context.schema.json`. Refs must follow `notes.N#`, `photos.P#`, `photos.P#.d#`, `evidence.E#`, `timeline.T#`, `map.E#` (no `context.*` refs or `@r#` revision suffixes in `evidence_refs`).
3. **Absent Module 3 Spatial Map:** When Module 3 is deferred/absent, emit `"map": {"evidence_positions_summary": []}` and `"map_ref": null` on evidence items.
4. **Shared `groq_rate_limiter` Reuse:** Reuse `src.llm.groq_rate_limiter` (`acquire()` / `update_from_response()`) across C3 extraction and Module 1 analysis without modifying `src/llm/client.py`.
5. **Case Isolation & Immutability:** Enforce composite `(case_id, <entity_id>)` foreign keys with `ON DELETE RESTRICT` in SQLite; never overwrite or delete immutable original photographs (`photos/originals`).
6. **Module 3 Deferred:** Strictly zero premature spatial or report tables in `001_initial_schema`.

---

## 3. C9 Freeze Checklist (14 Items — `13/14` Local Complete; Item 13 Pending Owner Git Push/CI)

1. `[PASS]` `src/persistence/`, `src/case_context/`, `src/timeline/`, and builder/CLI modules implemented with clean separation of concerns.
2. `[PASS]` `001_initial_schema` & additive `002_evidence_events` verified with checksums, `PRAGMA foreign_keys = ON`, `WAL` mode, `BEGIN IMMEDIATE` write concurrency (8-thread independent-connection test), and zero spatial/report tables.
3. `[PASS]` Strict case isolation verified across all child tables (`ON DELETE RESTRICT`, composite FKs).
4. `[PASS]` Atomic asset+DB rollback, pre-existing asset protection, all-or-nothing `import_legacy_yolo_case`, and 5 C4 failure-injection tests verified; live Groq v3 (`reports/context_eval_groq_20261212_040907.*`) passed all 9 locked thresholds (`0` drops, `0.8824` precision, `1.0` recall/attr/unc).
5. `[PASS]` Hot SQLite + asset backup and SHA-256-verified restore tested against tampering.
6. `[PASS]` Note revisions and timeline uncertainty/conflicts preserved without silent overwriting.
7. `[PASS]` Groq rate-limiter singleton reuse verified offline & live (`19.78 s` gap, `0` 429s) without modifying `src/llm/client.py`.
8. `[PASS]` Module 2 JSON-to-SQLite sync/import verified without modifying `src/yolo/*`.
9. `[PASS]` Generated `case_context` passes `schemas/case_context.schema.json` Draft-07 validation and `src/analysis/refs.py`.
10. `[PASS]` Frozen `src/analysis/tier_a.py`, `pipeline.py`, and `validator.py` execute cleanly on built contexts.
11. `[PASS]` Token budgeting (`4,000` tokens, zero silent truncation) implemented and verified in `CaseContextPromptBuilder`.
12. `[PASS]` All existing `270` baseline tests + `37` C1–C8/hardening offline tests pass (`307 passed`, `pytest -q`, exit `0`), plus `check_fixtures.py` (`13/13`) and `check_refs.py` (`13/13`).
13. `[PENDING OWNER GIT COMMIT/PUSH]` Clean checkout and GitHub Actions CI verification pass (owner manages Git commit/push & CI).
14. `[PASS]` `PLAN.md`, `README.md`, `PROJECT_BRIEF.md`, `full _roadmap.md`, and `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md` synchronized with exact verified metrics.
