# Module 6 — Forensic PDF Report Generation Handover Specification

**Repository:** `kumarsiddharth05/AI_Assisted_Crime_Scene_Investigation_System`  
**Module:** Module 6 — Forensic PDF Report Generation (`src/reporting/`)  
**Status:** **COMPLETE — CONDITIONAL FREEZE** *(22/23 Local Gates PASS; Pending Only Gate 23 — Owner-Managed GitHub Actions CI)*  
**Date:** 13 December 2026  

> [!IMPORTANT]
> **Freeze Verdict (`22/23` Local Gates PASS; `1/23` Pending):**
> - All software phases **R0–R9** are implemented and verified offline (**364/364** `pytest -q`, **13/13** fixtures, **13/13** refs, `PyMuPDF` visual bounding-box audit `0` blank / `0` clipped / `0` overlapping body blocks, `10` PDF outline bookmarks, real Chrome `159.0.8154.58` browser report E2E `BROWSER_REPORT_E2E_PASS` with `0` console/page errors, and preserved sample PDFs under `reports/samples/`).
> - **Explicitly Pending:** **Gate 23** — Owner-Managed GitHub Actions CI clean-checkout verification after push.

---

## 1. Scope, Architecture & Frozen Boundaries

Module 6 (`src/reporting/`) generates structured, traceable, investigator-facing PDF reports from the system's persisted SQLite and managed-asset records while remaining strictly independent of the LLM `CaseContextPromptBuilder` (`src/case_context/prompt_builder.py`).

- **Module Layout (`src/reporting/`):**
  - `src/reporting/exceptions.py`: `ReportingError` hierarchy (`ReportValidationError`, `ReportCollectionError`, `ReportRenderError`, `ReportPersistenceError`, `ReportIntegrityError`).
  - `src/reporting/config.py`: `ReportConfig` (`include_*` section toggles, locked `include_limitations_and_provenance=True`, `detail_card_threshold=8`, `max_photo_width_px`, JPEG quality, `Vera` font paths).
  - `src/reporting/models.py`: Typed, frozen/structured report DTOs (`ReportDocument`, `ReportCoverMetadata`, `ReportPhotoItem`, `ReportEvidenceItem`, `ReportContextItem`, `ReportNoteItem`, `ReportSpatialPlaneSection`, `ReportTimelineSection`, `ReportAnalysisSection`, `ReportRevisionSummary`, `ReportIntegrityStatus`, etc.).
  - `src/reporting/collector.py`: Strictly read-only `ReportDataCollector` composing all 5 upstream services and computing deterministic `source_fingerprint_sha256`.
  - `src/reporting/styles.py`: Centralized restrained typography, palette, table builders, `keepWithNext` heading rules, and `20 * mm` page margins.
  - `src/reporting/visuals.py`: EXIF-safe Pillow image downscaling (`prepare_report_image_bytes`), confirmed-only SAM 3 `.npz` mask overlays (`render_confirmed_evidence_overlay`), detail-card crops (`extract_evidence_crop`), and rectified spatial map rendering (`render_annotated_spatial_map`).
  - `src/reporting/renderer.py`: ReportLab Platypus 10-section PDF composer (`ReportPdfRenderer`) with `_SectionBookmark` outline entries, running header/footer, and two-pass `Page X of Y`.
  - `src/reporting/repository.py` & `src/reporting/service.py`: `ReportRepository` and `ReportGenerationService` backed by additive SQLite Migration `4` (`004_report_generation`).
  - `src/reporting/synthetic_case.py`: Reusable 5-module synthetic investigation factory using only production services (`build_synthetic_reporting_case`).
  - `src/reporting/__main__.py`: CLI entrypoint (`python -m src.reporting`).
- **Strict Read-Only Upstream Boundary:**
  - Zero writes to `cases`, `notes`, `context_records`, `extraction_runs`, `extraction_candidates`, `photos`, `detection_runs`, `detection_candidates`, `evidence`, `evidence_events`, `timeline_events`, `timeline_sources`, `spatial_*`, or `analysis_*`.
  - Persistence writes are restricted exclusively to `reports`, `report_revisions`, `case_counters` (counter key `"report"`), and `workspace/cases/<case_id>/reports/`.
- **Zero External Runtime Dependencies:** Zero LLM, Roboflow, network, or GPU calls; `reportlab>=4.0.0` and `pypdf>=4.0.0` declared in `pyproject.toml`.
- **Frozen Module Integrity:** Zero modifications to frozen Module 1 (`src/analysis/*`, `src/llm/*`, `src/workflow/*`, `schemas/*`, `cases/*`), frozen Module 2 (`src/yolo/*`), or Migrations `1–3`.

---

## 2. Data Sources & Authority Separation Policy

`ReportDataCollector` retrieves case state exclusively through the existing module services:
- `CaseContextService` (case metadata, active notes with revision attribution, confirmed active `context_records` across all 8 categories).
- `SQLiteYoloStore` (original photo records, live SHA-256 integrity checks, confirmed evidence records, linked `.npz` masks).
- `TimelineService` (deterministic ordered events, approximate/interval precision, unresolved entries, overlapping/conflicting accounts).
- `SpatialMappingService` (rectified planes, `quality_state`, confirmed evidence positions, landmarks, non-stale measurements, Monte Carlo uncertainty `error_model` and status).
- `CaseAnalysisService` (latest current or explicitly requested historical `ANL###` run, Tier A flags, Tier B validated findings, `result_state`, dotted refs, `is_current_state`).

**R1.2 Inclusion / Exclusion Authority Firewall:**
- **Excluded from confirmed sections:** `pending`, `rejected`, and `stale` extraction candidates; `unreviewed` and `dismissed` visual detections; `stale` spatial positions or measurements; historical analysis runs unless explicitly requested (`HISTORICAL SNAPSHOT` banner).
- **Dynamic Disclosures (Never Hardcoded):** Calibration `quality_state`, Monte Carlo `error_model` / `reliability_state`, and Module 3 Phase S10 physical mock-scene validation status (`PENDING`) are read dynamically from actual persisted records and configuration state.

---

## 3. ReportLab Composition, Visuals & Layout

- **10-Section Platypus Structure:** Cover Page & Provenance Summary, Executive Overview, Case Context & Investigator Notes Appendix, Evidence Inventory & Detail Cards / Compact Table, Photographic Inspection Figures, Multi-Plane Spatial Mapping Figures & Measurements, Deterministic Timeline Reconstruction, Analytical Findings (Tier A & Tier B), Unresolved Items & Limitations, and Revision & Integrity Provenance.
- **Typography & Escaping:** Uses ReportLab bundled distributable `Vera*.ttf` fonts (`Helvetica` fallback) and applies `xml.sax.saxutils.escape` to all investigator-supplied and extracted text.
- **Pagination & Navigation:**
  - `10` clickable PDF outline bookmarks (`Cover Page` + Sections `1.`–`9.`) via `_SectionBookmark(Flowable)`.
  - `keepWithNext=True` on `h1`/`h2`/`h3`, `KeepTogether` on visual figure cards, `repeatRows=1` on multi-page tables, and separated running header (`Case <id> | <report_ref>`) + footer (`AI-Assisted Investigation Report` | `Page X of Y`).
- **Visual Figures & Spatial Scale Rules:**
  - Original photographs are EXIF-safe downscaled via `prepare_report_image_bytes` without modifying original files.
  - Confirmed-only SAM 3 `.npz` overlays are rendered directly from persisted masks (zero SAM 3 re-inference).
  - Evidence items render as detail cards with crops when count $\le$ `detail_card_threshold` (`8`) and compact multi-page tables above threshold.
  - Spatial maps render proportional pixel-computed metric scale bars on calibrated metric planes, and strictly omit metric scale bars on `rectified_unscaled` planes.

---

## 4. Persistence, Revisions, Snapshots & Failure Recovery

- **Additive Migration `4` (`004_report_generation`):** Adds `reports` and `report_revisions` tables with composite `(case_id, ...)` foreign keys while preserving Migrations `1–3` checksums.
- **Immutable Revisions:** Each generated PDF receives a monotonic identifier `RPT###.R#` written to `workspace/cases/<case_id>/reports/<report_id>/<report_id>.R<n>.pdf` alongside its SHA-256 digest and `source_fingerprint_sha256`.
- **Read-Time `is_current_state`:** Comparing a stored revision's `source_fingerprint_sha256` against the live collector fingerprint classifies each revision as `Current` or `Historical` without mutating historical PDFs.
- **Atomic Persistence & Failure Recovery:** Writes execute under `BEGIN IMMEDIATE`; failed generations clean up only newly written PDF artifacts while leaving all earlier revisions and upstream records intact.
- **Integrity & Backup Integration:** `InvestigationWorkspace.verify_workspace_integrity()` verifies `report_revisions` SHA-256 digests against on-disk PDFs, and `create_backup()` / `restore_backup()` include all report records and PDF files.

---

## 5. Interfaces (CLI & Browser Workflow)

### CLI (`python -m src.reporting`)
- Supports workspace selection (`--workspace`), case ID (`--case-id`), output path (`--output`), section toggles (`--no-photos`, `--no-spatial`, `--no-timeline`, `--no-analysis`, `--no-notes`), historical analysis selection (`--analysis-run-id`), and synthetic demo generation (`--synthetic-demo`).
- Mandatory limitations & provenance disclosures remain locked (`include_limitations_and_provenance=True`).

### Browser Workflow (`SpatialWorkspaceServer` in `src/spatial/web_server.py`)
- **Endpoints (localhost `127.0.0.1`, origin & size guarded):**
  - `GET /api/cases/<case_id>/reports` — list persisted `RPT###.R#` revisions with live `is_current_state`.
  - `POST /api/cases/<case_id>/reports/generate` — generate and persist a new report revision.
  - `GET /api/cases/<case_id>/reports/<rev_id>/pdf` — stream `application/pdf` (`Content-Disposition: inline`, or `attachment` with `?download=1`).
  - `GET /api/cases/<case_id>/reports/<rev_id>/integrity` — verify live SHA-256 integrity of a stored revision.
- **UI Panel (`src/spatial/web/`):** Investigation Report Generation panel with `generateReportBtn`, `regenerateReportBtn`, locked Limitations & Provenance checkbox, optional section toggles, `#reportList` (`Current` / `Historical` badges), and native PDF `<iframe id="reportPreviewFrame">`.

---

## 6. Sample Outputs & Verification Evidence

- **Preserved Sample PDFs:**
  - `reports/samples/sample_complete_CASE_RPT_001.pdf` (`583,861` bytes, `6` pages, `sha256=b1d1136387076ef53b1745da0799a106196f6100519dfe8ef22a4dfb2ef97f80`)
  - `reports/samples/sample_minimal_CASE_MIN_001.pdf` (`48,694` bytes, `3` pages, `sha256=84837d704a96b3eef41d17ea9ffa3fcbf9a6c64909720d412bcb947f64dce176`)
- **`PyMuPDF` Visual Inspection (`tests/test_reporting_practical.py`):**
  - `0` blank pages, `0` clipped text/figure blocks, `0` overlapping body blocks, `10` clickable PDF outline bookmarks.
- **R9.6 CPU & Size Benchmarks (`tests/test_reporting_practical.py`):**
  - `minimal`: `3` pages, `48,695` bytes, `149.95 ms`
  - `complete`: `6` pages, `583,856` bytes, `2,257.03 ms`, `10` outline entries
  - `image_heavy_4photos`: `8` pages, `823,703` bytes, `3,046.67 ms`
  - `large_3000w_15ev`: `8` pages, `78,212` bytes, `610.15 ms`
- **Real Chrome Browser E2E (`scripts/verify_reporting_browser.py` on `Google Chrome 159.0.8154.58`):**
  - End-to-end generate `RPT001.R1` → native iframe preview → download → server restart durability → add note `N4` → verify `.R1` transitions to `[Historical]` (byte-identical) & regenerate `RPT001.R2` `[Current]` → **`BROWSER_REPORT_E2E_PASS (0 console errors, 0 page exceptions)`**.
- **Full Offline Verification Suite:**
  - `python -B -m pytest -q`: **`364 passed`** (exit `0`)
  - `python -B scripts/check_fixtures.py`: **`13/13` valid** (exit `0`)
  - `python -B scripts/check_refs.py`: **`13/13` resolved** (exit `0`)

---

## 7. Empirical Unicode Support & Known Limitations

- **Empirically Verified Supported under Bundled `Vera.ttf`:**
  - English ASCII, Latin-1/Extended characters (`é`, `ö`), math/typographic punctuation (`±`, `°`, `–`, `—`, `µ`), and XML special-character escaping (`<`, `>`, `&`, `"quotes"`).
- **Empirically Verified Unsupported under Bundled `Vera.ttf`:**
  - Devanagari (`साक्ष्य`) and complex Indic scripts (`Devanagari_under_Vera_preserved=False`); supporting these scripts requires registering an external shaping-capable TTF font not bundled in default ReportLab.
- **Additional System Boundaries:**
  - Module 3 Phase S10 physical mock-scene validation remains pending (dynamically disclosed in spatial report sections).
  - Unified application navigation (Module 7, if later defined) and final desktop/Material 3 UI polish (Module 8) remain outside Module 6.

---

## 8. Exact 23-Gate Module 6 Freeze Checklist & Verdict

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

**FREEZE READINESS: CONDITIONAL PASS (22/23 Local Gates PASS; Pending Only Gate 23 — Owner-Managed GitHub Actions CI)**
