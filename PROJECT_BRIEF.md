# PROJECT BRIEF
# Module 3 — OpenCV Planar Spatial Mapping (Phases S0–S11)

**Project:** AI-Assisted Crime Scene Investigation and Evidence Analysis System  
**Active Build:** Module 3 — OpenCV Planar Spatial Mapping (`src/spatial/`)  
**Document Type:** Active Engineering Specification  
**Status:** **IMPLEMENTATION COMPLETE & SYNTHETICALLY VERIFIED — CONDITIONAL FREEZE (Phases S0–S9 & S11 Complete; `29/31` Local Gates PASS; Phase S10 Physical Mock-Scene Validation & Owner GitHub Actions CI Pending)**  
**Date:** 12 December 2026  

> [!NOTE]
> **Governance & Frozen Modules:**
> - **Module 1 (LLM Analysis Engine)** is permanently frozen (`docs/LLM_MODULE_HANDOVER.md`).
> - **Module 2 (`facebook/sam3` Roboflow primary + Colab backup; YOLOv8 legacy)** is frozen (`CONDITIONAL PASS`, `docs/SAM3_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md`).
> - **Shared Persistence, Case Context (Module 5), Timeline (Module 4), Prompt Builder & CLI** are locally complete (`13/14` gates PASS, `docs/CASE_CONTEXT_TIMELINE_HANDOVER.md`).
> - `PROJECT_BRIEF.md` contains strictly the active specification for **Module 3 (Phases S0–S11)**.

---

## 1. Verified Stage S0 Contracts (Non-Negotiable)

1. **Canonical Image Orientation & Coordinates:**
   - Original photos under `workspace/cases/<case_id>/photos/originals/` are immutable. `PhotoRecord.width`/`height` store raw encoded dimensions while `DetectionCandidate.image_width`/`image_height` and `.npz` masks `(H, W)` are display-oriented (`0`-based edges `[0, W] × [0, H]`; pixel center `(col + 0.5, row + 0.5)`).
   - `cv2 5.1.0` `IMREAD_COLOR` and `PIL.ImageOps.exif_transpose` produce identical display-oriented dimensions and corner orientations across all 8 EXIF tags (1–8). Never double-transpose.
2. **Double-Precision Homography & Safety Boundaries:**
   - All homographies (`H: image -> plane`, `H_inv: plane -> image`) are computed in `float64` via `cv2.findHomography(..., method=0)` fitting all approved correspondences (zero silent RANSAC dropping).
   - Reject `< 4` correspondences, non-finite inputs, collinear triples, concave/bowtie quads, unscaled quads without `aspect_ratio`, horizon crossings (`w = h31*u + h32*v + h33` sign change or near-zero), and extreme ill-conditioning.
   - Distinguish fitting residuals (`is_independent_accuracy=False`) from independent checkpoint accuracy (`quality_state`: `"invalid"`, `"unverified"`, `"warning"`, `"checkpoint_verified"` — never `"certified"`).
3. **Frozen Module 1 Single-Plane Analytical Contract (`schemas/case_context.schema.json`):**
   - `map` is a single top-level object (`room`, `dimensions_m`, `reference_points`, `evidence_positions_summary`, `xy_optional` as a list of dicts with `"ref": "map.E#"`).
   - `evidence[*].map_ref` is `"map.E#"` or `null`.
   - Unscaled `rectified_unscaled` planes omit `dimensions_m` and numeric meter claims; multi-plane cases export only the designated primary analytical plane; unconfirmed/stale projections are excluded; multi-photo observations resolve to one canonical position per `map.E#`.
4. **Persistence & Packaging:**
   - Spatial tables are introduced solely via additive SQLite Migration `3` (`003_*`), with binary artifacts under `workspace/cases/<case_id>/spatial/`.
   - Core dependency `"opencv-python-headless>=4.8.0"` declared in `pyproject.toml` for headless CI compatibility.

---

## 2. Scope (Phases S0–S11) & Explicit Exclusions

- **Included Scope:**
  - `S0`: Read-only inspection (Complete).
  - `S1`: Standalone deterministic geometry, calibration validation, checkpoint diagnostics & PNG rectification (`src/spatial/{exceptions,config,coordinates,geometry,rectification}.py`).
  - `S2–S11`: Canvas prototype, additive Migration `3` & SQLite spatial store, multi-plane/multi-photo evidence projection, Draft-07 `case_context` exporter wiring, CLI integration, regression testing, and handover freeze.
- **Explicitly Excluded:**
  - No 3D reconstruction or photogrammetry (COLMAP, SfM).
  - No automatic scale estimation, object height estimation, or camera intrinsics calibration.
  - No multi-image panorama stitching, SIFT/ORB/RANSAC auto-matching.
  - No SciPy or web frontend frameworks.

---

## 3. S11.5 Completion Gates (31-Gate Checklist)

1. `[PASS]` S0 read-only audit completed (8-EXIF parity, schemas, refs, Tier A/B, packaging).
2. `[PASS]` `opencv-python-headless>=4.8.0` declared in `pyproject.toml` `[project.dependencies]`.
3. `[PASS]` Canonical coordinate dataclasses & explicit pixel-edge/center conversions (`src/spatial/coordinates.py`).
4. `[PASS]` All-8-EXIF canonical image loader without double rotation.
5. `[PASS]` `float64` `four_point` & `multipoint` homography estimation (`method=0` + Hartley-normalized DLT SVD, zero silent outlier dropping).
6. `[PASS]` Correspondence validation (bounds, duplicates, collinearity, concave/bowtie quads, dimensions/aspect ratio).
7. `[PASS]` Hartley-normalized condition number, inverse consistency & denominator/horizon checks.
8. `[PASS]` Fitting residuals (`is_independent_accuracy=False`), `±1 px` sensitivity & multipoint LOO residuals.
9. `[PASS]` Independent checkpoint evaluation & honest `quality_state` (`unverified`/`warning`/`checkpoint_verified`).
10. `[PASS]` Metric-vs-raster separation, `valid_mask`, safe pixel limits/clamping & deterministic PNG rectification.
11. `[PASS]` Offline S1 geometry & rectification unit tests passing (`8/8` `pytest`).
12. `[PASS]` Thin end-to-end canvas prototype (`S2` — `src/spatial/web_server.py`, `src/spatial/web/*`, `4/4` `tests/test_spatial_prototype.py`).
13. `[PASS]` Additive SQLite Migration `3` (`003_spatial_mapping`) with composite FKs & checksum integrity (`11` spatial tables, Migrations `1` & `2` checksums preserved).
14. `[PASS]` Spatial artifact persistence & `verify_workspace_integrity()` wiring (`spatial/{rectified,overlays,exports}` + `diagnose_spatial_integrity`).
15. `[PASS]` Hot backup & SHA-256 restore coverage for spatial artifacts.
16. `[PASS]` Plane calibration lifecycle (`uncalibrated` -> `rectified_unscaled` / `metric_calibrated`, append-only `.R#` revisions, read-time dependency staleness).
17. `[PASS]` Multi-plane room/surface support & primary analytical plane designation (`spatial_export_selections` + multi-plane storage).
18. `[PASS]` Evidence projection from confirmed `evidence.E#` / detection anchors (never unreviewed auto-promotion).
19. `[PASS]` Multi-photo observation reconciliation to one canonical position per `map.E#`.
20. `[PASS]` Re-calibration / photo-edit stale marking for dependent spatial projections.
21. `[PASS]` Landmark & measurement overlay rendering without modifying immutable originals.
22. `[PASS]` Single-plane Draft-07 `map` & `evidence[*].map_ref` export (`refs.py` `"map.E#"` verified).
23. `[PASS]` Unscaled `rectified_unscaled` meter-suppression & unconfirmed/stale export exclusion.
24. `[PASS]` Frozen `tier_a.py` (`A5`, `A7`, `A8`) & `spatial_inconsistency` gate integration.
25. `[PASS]` `CaseContextPromptBuilder` & `CaseAnalysisService` staleness invalidation on spatial updates.
26. `[PASS]` Complete localhost Canvas workspace (`python -m src.spatial`) with all 11 buttons & 3 selectors wired (`src/spatial/web/workspace.js`), real Chrome (`159.0.8154.58`) E2E verified (`0` console errors, `0` page exceptions, zoom/pan/marker-drag/resize/restart durability), & zero `src/yolo/*` or `src/analysis/*` edits.
27. `[PASS]` End-to-end synthetic spatial investigation lifecycle, concurrent `BEGIN IMMEDIATE` revision integrity (`8/8` persistence tests), S9 acceptance (`PASS`), & `--mode boundary` numerical boundary evaluation (`PASS`).
28. `[PASS]` Full offline test suite passes (`pytest -q`: `349 passed`, exit `0`).
29. `[PASS]` `scripts/check_fixtures.py` (`13/13`), `scripts/check_refs.py` (`13/13`), & `docs/SPATIAL_MAPPING_MODULE_HANDOVER.md` synchronized (`29/31` local gates PASS).
30. `[PENDING]` Phase S10 Physical Mock-Scene Validation (owner tape-measured mock crime-scene photos pending).
31. `[PENDING]` Owner-Managed GitHub Actions CI clean-checkout verification after push.

> **Checklist Reconciliation Note:** Roadmap `§S11.5` sums to **31** gates (`1+6+2+5+3+3+1+2+3+2+3 = 31`). Earlier drafts merged S10 Physical Mock-Scene Validation and GitHub Actions CI into Gate 31; both `PROJECT_BRIEF.md` and `docs/SPATIAL_MAPPING_MODULE_HANDOVER.md` are now identically aligned at **29/31 `[PASS]`** and **2/31 `[PENDING]`** (Gates `30` and `31`) with zero merged requirements.
