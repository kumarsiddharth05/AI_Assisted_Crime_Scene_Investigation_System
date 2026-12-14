# PROJECT_BRIEF — Active Module Specification

## 1. Active Module: **Module 6 — Forensic PDF Report Generation (`src/reporting/`)**

**Status:** **COMPLETE — CONDITIONAL FREEZE (`22/23` Local Gates PASS; `364/364` offline pytest, `15/15` reporting tests, `13/13` fixtures & refs; Pending Only Gate 23 — Owner-Managed GitHub Actions CI)**  
**Prior Modules:**
> - **Module 1 (LLM Analysis)** is frozen (`163/163` tests, `13/13` fixtures, `13/13` refs, `docs/LLM_MODULE_HANDOVER.md`).
> - **Module 2 (`facebook/sam3` Roboflow primary + Colab backup; YOLOv8 legacy)** is frozen (`CONDITIONAL PASS`, `270/270` tests, `docs/SAM3_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md`).
> - **Shared Persistence, Case Context (Module 5), Timeline (Module 4), Prompt Builder & Integrated CLI** are locally complete (`307/307` tests, `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`).
> - **Module 3 (OpenCV Planar Spatial Mapping)** is conditionally frozen (`29/31` local gates PASS; `2/31` pending: Phase S10 Physical Mock-Scene Validation & Owner GitHub CI; `349/349` tests, `docs/SPATIAL_MAPPING_MODULE_HANDOVER.md`).

---

## 2. Verified Phase R0 Contracts & 8 Execution Refinements

### Verified R0 Findings
- **Persistence (`src/persistence/`):** `CORE_MIGRATIONS` is at version `3` (`003_spatial_mapping`); Module 6 adds strictly additive Migration `4` (`004_report_generation`) in R8. `CASE_ASSET_SUBDIRS` already includes `"reports"`; `verify_workspace_integrity()`, `create_backup()`, and `restore_backup()` extend cleanly to `report_artifacts`.
- **Upstream Read-Only Retrieval APIs:** Composes `CaseContextService`, `ContextExtractionService`, `SQLiteYoloStore`, `TimelineService`, `SpatialMappingService`, and `CaseAnalysisService` without modifying any upstream module.
- **Browser Integration (`SpatialWorkspaceServer`):** `src/spatial/web_server.py` exposes localhost-only origin/size-guarded `/api/cases/<case_id>/...` routes for report listing, generation, `application/pdf` preview, and download.
- **Tooling:** `reportlab>=4.0.0` (with bundled `Vera*.ttf`) + `pypdf>=4.0.0` (pure-Python CI wheel) declared in `pyproject.toml`; local `PyMuPDF` (`fitz`) also available for visual page rendering checks.

### 8 Owner Execution Refinements
1. **Prototype-first:** Build `ReportDataCollector` + working multi-page ReportLab PDF early (Phase R1).
2. **Minimal browser + persistence before advanced polish:** Implement R7-lite + R8 before R6 advanced layout polish.
3. **Strict read-only upstream boundary:** Zero mutations to `cases`, `notes`, `context_records`, `photos`, `detections`, `evidence`, `timeline_events`, `spatial_*`, or `analysis_*`.
4. **Dynamic disclosures:** Extract actual `quality_state`, `error_model`, `reliability_state`, and physical validation status dynamically—never hardcode static claims.
5. **English-first verified Unicode:** Use ReportLab bundled `Vera*.ttf` with `xml.sax.saxutils.escape` on all investigator text.
6. **Single reusable 5-module synthetic investigation:** Shared factory in `src/reporting/synthetic_case.py` using only production services.
7. **Authority separation:** Never mix `pending`/`rejected`/`stale` extraction candidates or `unreviewed`/`dismissed` detections into confirmed sections.
8. **TOC/bookmarks secondary:** Correctness, traceability, dynamic disclosures, and clean multi-page flow first.

---

## 3. Module 6 Phases (R0–R10) & 23-Gate Freeze Checklist

- **Sequence:** `R0` (Read-Only Audit) → `R1` (Collector, Synthetic Case & PDF Prototype) → `R2–R5` (Core Content, Visual Figures, Spatial Figures & Analytical Integration) → `R7-lite & R8` (Migration `4`, Report Persistence & Browser Endpoints) → `R6` (Typography, TOC/Bookmarks & Layout Polish) → `R9` (Verification, Determinism & Visual Inspection) → `R10` (Permanent Handover & Freeze).

### 23-Gate Module 6 Freeze Checklist
1. `[PASS]` R0 read-only upstream API, browser seam & PDF tooling audit completed.
2. `[PASS]` `reportlab>=4.0.0` and `pypdf>=4.0.0` declared in `pyproject.toml` and verified offline.
3. `[PASS]` `ReportConfig`, typed `models.py`, and `ReportingError` hierarchy implemented.
4. `[PASS]` Strictly read-only `ReportDataCollector` composing all 5 upstream services.
5. `[PASS]` Authority firewall enforced (`pending`/`rejected`/`stale` & `unreviewed`/`dismissed` excluded from confirmed sections).
6. `[PASS]` Reusable 5-module synthetic investigation factory (`src/reporting/synthetic_case.py`).
7. `[PASS]` First working multi-page ReportLab prototype (`src/reporting/renderer.py`, CLI `python -m src.reporting`).
8. `[PASS]` Executive summary, case metadata, and deterministic `source_fingerprint_sha256`.
9. `[PASS]` Full investigator notes (with revision attribution) & confirmed 8-category context records.
10. `[PASS]` Evidence inventory & photographic inspection figures (live SHA-256 `integrity_ok`, EXIF-safe, SAM 3 mask overlays).
11. `[PASS]` Deterministic timeline section (ordered, approximate, interval, unresolved, overlapping/conflicting accounts).
12. `[PASS]` Spatial mapping figures (rectified plane, evidence markers, landmarks, measurements + dynamic MC uncertainty & validation disclosures).
13. `[PASS]` Analytical findings section (Tier A flags + Tier B validated findings, `result_state`, dotted refs, `is_current_state`).
14. `[PASS]` Additive SQLite Migration `4` (`004_report_generation`) preserving Migrations `1–3` checksums.
15. `[PASS]` Persisted `report_revisions` SHA-256 verification wired into `verify_workspace_integrity()` & backup/restore.
16. `[PASS]` Minimal `SpatialWorkspaceServer` report endpoints (`/reports`, `/reports/generate`, `/pdf` inline preview & attachment download, `/integrity`).
17. `[PASS]` Professional multi-page layout, running header/footer, `Page X of Y`, XML-safe escaping, clickable PDF outline bookmarks, & empirically verified English/Latin/math Unicode.
18. `[PASS]` Missing/incomplete/tampered case degradation verified (zero fabricated values).
19. `[PASS]` Real PDF parsing (`pypdf`/`PyMuPDF`), automated visual bounding-box audit (`0` blank/clipped/overlapping pages), 12-scenario practical suite, sample PDFs, & real Chrome E2E (`0` console/page errors).
20. `[PASS]` Full offline `pytest -q` regression suite passes (`364 passed`) with zero frozen-module edits.
21. `[PASS]` `scripts/check_fixtures.py` (`13/13`) and `scripts/check_refs.py` (`13/13`) pass.
22. `[PASS]` `docs/REPORT_GENERATION_MODULE_HANDOVER.md` authored & governance docs synchronized.
23. `[PENDING]` Owner-Managed GitHub Actions CI clean-checkout verification after push.
