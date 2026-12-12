# Module 3 — OpenCV Planar Spatial Mapping Handover Specification

**Repository:** `kumarsiddharth05/AI_Assisted_CrimeInvestigation_and_Evidence_Analysis_System`  
**Module:** Module 3 — OpenCV Planar Spatial Mapping (`src/spatial/`)  
**Status:** **IMPLEMENTATION COMPLETE & SYNTHETICALLY VERIFIED — CONDITIONAL FREEZE** *(Pending Phase S10 Physical Mock-Scene Validation & Owner-Managed GitHub Actions CI)*  
**Date:** 12 December 2026  

> [!IMPORTANT]
> **Freeze Verdict (`29/31` Local Gates PASS; `2/31` Pending):**
> - All software phases **S0–S9** are implemented and verified offline (**345/345** `pytest -q`, **13/13** fixtures, **13/13** refs, S9 locked synthetic acceptance **`PASS`**).
> - **Explicitly Pending:** (1) **Phase S10 Physical Mock-Scene Validation** (physical mock-scene photographs are not present locally; synthetic pinhole verification is **not** physical validation), and (2) **Owner-Managed GitHub Actions CI** verification after push.

---

## 1. Architecture & Module Boundaries

Module 3 (`src/spatial/`) is structured into strictly layered components:
- **Standalone Pure Math & Domain Contracts** (zero `sqlite3`, `scipy`, `src.persistence`, `src.yolo`, `src.llm`, or `src.analysis` imports):
  - `src/spatial/exceptions.py`: `SpatialError` hierarchy (`CoordinateError`, `CalibrationValidationError`, `HomographyStabilityError`, `RectificationError`, `SpatialPersistenceError`, `SpatialIntegrityError`, `RevisionConflictError`).
  - `src/spatial/config.py`: calibration states, methods, quality states, stability thresholds, and safe raster limits (`MAX_RECTIFIED_SIDE_PX = 4096`, `MAX_RECTIFIED_PIXELS = 16_000_000`).
  - `src/spatial/coordinates.py`: `CanonicalImagePoint`, `PlanePoint`, `RasterPoint`, `Correspondence`, `CanonicalImage`, pixel-edge/center conversions, and EXIF-safe `load_canonical_image`.
  - `src/spatial/geometry.py`: `validate_correspondences`, `estimate_homography`, `evaluate_checkpoints`, `image_to_plane`, `plane_to_image`, `is_point_in_supported_region`.
  - `src/spatial/rectification.py`: `rectify_planar_image` returning deterministic PNG bytes and `valid_mask`.
  - `src/spatial/positioning.py`: `validate_mask_dimensions`, `suggest_mask_centroid`, `suggest_contact_point`, `build_manual_point`.
  - `src/spatial/measurements.py`: `UNMODELLED_ERROR_LIMITATIONS`, `MEASUREMENT_TYPES`, `compute_pairwise_measurement`, `compute_landmark_distance`, `describe_plane_axis_direction`.
  - `src/spatial/uncertainty.py`: `UncertaintyConfig`, `CalibratedPointSpec`, `simulate_distance_uncertainty`, `simulate_landmark_distance_uncertainty`, `simulate_position_uncertainty`.
  - `src/spatial/multiphoto.py`: `evaluate_position_comparability`, `compute_cross_photo_discrepancy`, `resolve_analytical_selection`.
- **SQLite Persistence & Service Layer:** `src/spatial/models.py`, `src/spatial/repository.py`, `src/spatial/service.py` (`SpatialMappingService`), backed by additive SQLite Migration `3` (`003_spatial_mapping` in `src/persistence/migrations.py`).
- **Localhost Canvas Workspace:** `src/spatial/web_server.py` (`SpatialPrototypeServer` for S2 demo; `SpatialWorkspaceServer` for S7 persistent workspace), `src/spatial/__main__.py`, and vanilla HTML5/ES6 frontend under `src/spatial/web/`.
- **Analytical Integration Adapter:** `src/spatial/exporter.py` (`SpatialAnalyticalExport`, `build_spatial_analytical_export`) consumed via a narrow hook in `src/case_context/prompt_builder.py`.
- **Independent Synthetic Evaluation:** `src/spatial/evaluation.py`, `src/spatial/eval_fixtures/spatial_acceptance_v1.json`, and `scripts/evaluate_spatial_mapping.py`.
- **Frozen Module Integrity:** Zero modifications were made to frozen Module 1 (`src/analysis/*`, `src/llm/*`, `src/workflow/*`, `schemas/*`, `cases/*`) or frozen Module 2 (`src/yolo/*`).

---

## 2. Coordinate Contract

- **Original vs. Canonical Pixels:** Original photographs under `workspace/cases/<case_id>/photos/originals/` are immutable (`PhotoRecord.width`/`height` store raw encoded dimensions). All spatial coordinates operate in full-resolution EXIF-transposed canonical display space: continuous 0-based edges `[0, W] × [0, H]` and pixel centers `(col + 0.5, row + 0.5)`. Verified 1:1 across all **8 EXIF orientations** (`1..8`, including mirrored tags `2, 4, 5, 7`) without double-transposition.
- **Canvas Viewport Transform:** `CanvasViewport` (`src/spatial/web/canvas.js`) maps cleanly between CSS/DPR display coordinates, letterboxed fit scale, zoom/pan, and canonical `(u, v)` pixels.
- **Physical Plane Coordinates:** Rectangular plane corners follow `TL=(0, 0)`, `TR=(W, 0)`, `BR=(W, L)`, `BL=(0, L)` with `+X` rightward and `+Y` downward in `"meters"` (`metric_calibrated`) or `"relative"` (`rectified_unscaled`).

---

## 3. Calibration States & Methods

- **States (`CALIBRATION_STATES`):**
  1. `uncalibrated`
  2. `rectified_unscaled`: requires explicit `aspect_ratio > 0`; strictly suppresses all metric dimensions (`dimensions_m`) and meter claims.
  3. `metric_calibrated`: requires explicit positive physical width and length in `"meters"`.
- **Methods (`CALIBRATION_METHODS`):** `four_point` (`N = 4`) and `multipoint` (`N >= 4`). All homographies (`H: image -> plane`, `H_inv: plane -> image`) are computed in `float64` via `cv2.findHomography(..., method=0)` + Hartley-normalized DLT SVD fitting all approved correspondences with zero silent RANSAC outlier dropping.

---

## 4. Geometry Validation, Stability Diagnostics & Checkpoints

- **Validation & Rejection Guards:** Rejects `< 4` correspondences, non-finite inputs, out-of-bounds pixels, duplicate/too-close points (`MIN_POINT_SEPARATION_PX = 2.0`, `MIN_PLANE_SEPARATION = 1e-4`), collinear triples (`MIN_COLLINEAR_AREA_RATIO = 1e-4`), concave/bowtie quads, unscaled quads lacking `aspect_ratio`, projective horizon crossings (`w` sign change or `< MIN_DENOMINATOR_RATIO = 1e-3`), and extreme Hartley-normalized condition numbers (`MAX_NORMALIZED_CONDITION = 1e6`).
- **Quality States (`QUALITY_STATES`):** `"invalid"`, `"unverified"`, `"warning"`, `"checkpoint_verified"` (never `"certified"`).
- **Independent Accuracy Separation:** Fitting residuals, `±1 px` perturbation sensitivity, and multipoint leave-one-out residuals are explicitly flagged `is_independent_accuracy = False`. Independent validation checkpoints are stored separately (`spatial_checkpoints`) and evaluated via `evaluate_checkpoints`.

---

## 5. Measurement & Correlated Monte Carlo Uncertainty

- **Deterministic Measurements (`src/spatial/measurements.py`):** Computes exact Euclidean `planar_distance`, `dx_m`, `dy_m`, `angle_deg`, `landmark_distance`, `cross_photo_discrepancy`, and plane-axis-relative direction labels (`+X (right)`, `-X (left)`, `+Y (down)`, `-Y (up)`, `"coincident"` — never geographic N/S/E/W). Rejects unscaled, uncalibrated, unconfirmed, stale, off-plane, out-of-region, and cross-plane/cross-revision pairs.
- **Correlated Monte Carlo (`src/spatial/uncertainty.py`):** Pure NumPy deterministic-seed (`np.random.default_rng`) propagation (`1,000` default draws):
  - Shares ONE sampled homography `H_k` per draw when two points share `calibration_id` (`correlated_shared_calibration=True`), and shares sampled plane `(W_k, L_k)` across views when `dimension_uncertainty_m` is supplied (explicitly disclosing `dimensions_assumed_exact=True` when `None`).
  - Strictly executes `n_samples` without topping up rejected draws; transitions `reliability_state` to `"warning"` / `"unavailable"` above rejection thresholds.
  - S5.8 regularity check emits `"covariance_ellipse"` (`is_approximate_covariance_ellipse=True`) only when coverage and marginal skewness pass regularity bounds, falling back to `"sampled_region"` (`ellipse_params=None`) otherwise.
  - Always attaches all 8 `UNMODELLED_ERROR_LIMITATIONS`.

---

## 6. Persistence, Revisions, Read-Time Staleness & Asset Integrity

- **Additive Migration `3` (`003_spatial_mapping`):** Appended 11 spatial tables (`spatial_planes`, `spatial_plane_revisions`, `spatial_calibrations`, `spatial_calibration_revisions`, `spatial_control_points`, `spatial_checkpoints`, `spatial_positions`, `spatial_position_revisions`, `spatial_measurements`, `spatial_assets`, `spatial_export_selections`) with composite `(case_id, ...)` foreign keys (`ON DELETE RESTRICT`) while keeping Migrations `1` and `2` checksums unchanged.
- **Append-Only Revisions & Read-Time Staleness:** Stable monotonic IDs (`PL#`/`PL#.R#`, `CAL#`/`CAL#.R#`, `POS#`/`POS#.R#`, `MEAS#`, `SPA#`). Confirmed revisions are immutable; dependency staleness is computed deterministically at read time (`evaluate_calibration_status`, `evaluate_position_status`, `evaluate_measurement_status`).
- **Managed Assets & Integrity:** Rectified/overlay/export PNGs live under `workspace/cases/<case_id>/spatial/{rectified,overlays,exports}/`, tracked with SHA-256 in `spatial_assets`, wired into `verify_workspace_integrity()`, `diagnose_spatial_integrity()`, hot backup/restore, and newly-written-only failure rollback.

---

## 7. SAM 3 Integration & Investigator Positioning Workflow

- Reads `SQLiteYoloStore` photos, detections, `.npz` masks, and confirmed `evidence.E#` records read-only (`get_photo_visual_context`).
- Supports `manual`, `mask_centroid` (`mean + 0.5`), and `contact_point` (lowest-band median `x + 0.5, max_y + 0.5` with bbox fallback), each carrying explicit human-verification disclaimers.
- Enforces strict authority firewalls: dismissed detections rejected; unreviewed detections preview-only (`eligible_for_confirmation=False`) and blocked from drafts; confirmed `det_ref`, `in_supported_region=True`, and `plane_membership_confirmed=True` required for confirmation; `mark_evidence_off_plane` requires a non-empty reason and marks positions non-confirmable (`"marked_off_plane"`).

---

## 8. Multi-Photo Shared Coordinate Systems

- `evaluate_position_comparability` enforces the S6.2 comparability matrix (`non_metric_calibration`, `stale_or_unconfirmed_position`, `different_planes`, `incompatible_plane_revisions`).
- `compute_cross_photo_discrepancy` computes uncertainty-aware cross-photo discrepancy with `CROSS_PHOTO_POSSIBLE_EXPLANATIONS` and `CROSS_PHOTO_NON_ADJUDICATION_NOTICE` (never auto-declaring `"consistent"` or `"inconsistent"`).
- `resolve_analytical_selection` returns `"unmapped"`, `"single_eligible"`, `"selected"`, `"ambiguous_multiple_observations"`, or `"selection_stale"` — never averaging or auto-selecting observations.

---

## 9. Analytical Integration (`src/spatial/exporter.py` + `CaseContextPromptBuilder`)

- Enforces single-plane isolation (`spatial_plane_id` or unambiguous single-plane selection), metric-only export (`rectified_unscaled` emits empty `{"evidence_positions_summary": []}`), explicit multi-photo selection, read-time staleness, and live source-photo SHA-256 verification.
- Emits Draft-07-valid `map` (`dimensions_m`, `xy_optional` list items with `"ref": "map.E#"` resolved by frozen `src/analysis/refs.py`, `evidence_positions_summary`, `spatial_provenance`) and `evidence[*].map_ref`.
- Prohibits `h_img_to_plane`, `h_plane_to_img`, `homography`, `monte_carlo_samples`, `samples_raw`, and `rectified_bytes` in `case_context`. Preserves historical `ANL###` snapshots and flips `is_current_state = False` when spatial dependencies change.

---

## 10. Interactive Canvas Workspace & Runtime Launch

- **Launch Persistent Workspace (S7):** `python -m src.spatial --workspace-dir workspace --port 8765`
- **Launch In-Memory Synthetic Prototype (S2):** `python -m src.spatial --demo --port 8765`
- **Security & UI Features:** Strictly binds `127.0.0.1`; rejects non-localhost `Origin` (`403`), payloads `> 2 MiB` (`413`), and path traversal (`400`); LRU-caches canonical/mask PNGs; provides `drawPrecisionLoupe`, amber-circle vs. cyan-diamond checkpoint visuals, independent overlay toggles, `activeDraftSeq` debounce guard, and explicit Monte Carlo triggers.
- **Dependencies:** `opencv-python-headless>=4.8.0`, `numpy>=1.26.0`, `pillow>=10.0.0`.

---

## 11. Evaluation Evidence & Pending Physical Validation

- **Exploratory Operating Envelope Sweep (`reports/spatial_sweep_20261212_181134.{json,md}`):**
  - `43` scenarios executed in `331.6 ms` (`seed=1001`, `0` rejected).
  - Reliable regime (`tilt <= 45°`, `k1=0`, `click_error <= 2 px`): max error `0.010696 m`.
  - Warning regime (`tilt >= 70°` or `k1 <= -0.08`): high-tilt max `0.0444 m`, distorted max `0.0075 m`.
- **Locked Synthetic Acceptance (`reports/spatial_acceptance_20261212_181221.{json,md}`):**
  - **Verdict:** **`PASS`** (`fixture_version=1.0.0`, `fixtures_sha256=7c2b29a008d033c2c3faaded5a090f70051d1bb78bc31b01a4b7234af81a64b2`, `all_8_exif_passed=True`).
  - **Hard Invariants:** `invalid_geometry_detection_rate=1.0`, `non_finite_count=0`, `unscaled_metric_leaks=0`, `cross_plane_violations=0`, `unconfirmed_exports=0`, `stale_exports=0`, `original_photo_modifications=0`, `id_collisions=0`.
  - **Accuracy & Uncertainty:** ideal `position_rmse_m=1.4794e-15`, `distance_abs_error_m=4.44089e-16`, `checkpoint_rmse_m=1.79762e-15`; matched-noise (`±2 px`) `matched_position_rmse_m=0.0132548`, `distance_rel_error=0.00544961`, `uncertainty_coverage_matched=0.933333` (`width=0.0441233 m`, `mc_rejection_rate=0`); separate unmodelled distortion (`k1=-0.12`) `uncertainty_coverage_distorted=0.833333`, `distorted_position_rmse_m=0.0179411`; `cross_photo_disagreement_max_m=1.73422e-15`.
  - **CPU Benchmarks:** `image_decode_ms=45.34 ms`, `four_point_calibration_ms=4.33 ms`, `multipoint_calibration_ms=14.1 ms`, `rectification_800x600_ms=101.87 ms`, `mask_overlay_prep_ms=17.87 ms`, `monte_carlo_1000_ms=1519.66 ms`, `sqlite_persistence_tx_ms=103.75 ms`.
- **Targeted Numerical Boundary Evaluation (`reports/spatial_boundary_20261212_195113.{json,md}`, `seed=1001`, `2553.29 ms`):**
  - **Verdict:** **`PASS`** across `11` scenarios (`4` calibration rejections, `1` calibration warning, MC states `valid`, `warning`, `unavailable`).
  - **Regime 1 (Degenerate Geometry):** `near_collinear_corners` (`HomographyStabilityError`, denom ratio `3.33e-04 < 1.00e-03`), `sliver_quad` (`CalibrationValidationError`), `sub_minimum_area_quad` (`CalibrationValidationError`, `20.00 px^2 < 100.0`).
  - **Regime 2 (Foreshortening & Horizon):** `foreshortened_moderate_safe` (`cond=2.86e+00`, `denom_ratio=0.3529`), `foreshortened_extreme_warning` (`quality=warning`, `cond=9.63e+01`, `denom_ratio=0.01053`), `horizon_crossing_bowtie_rejected` (`CalibrationValidationError`).
  - **Regime 3 (Elevated Click Perturbations, `n_samples=300`):** `±2 px` (`valid`, `0.0%` rejected, `[1.775, 2.028] m`) → `±5 px` (`valid`, `0.0%`, `[1.602, 2.271] m`) → `±10 px` (`valid`, `1.3%`, `[1.350, 2.784] m`) → `±20 px` (`warning`, `19.3%`, `[0.766, 2.992] m`) → `±35 px` (`unavailable`, `48.3%`, `lower_p2_5=None`, `upper_p97_5=None`).
- **Real Headless Browser E2E (`scripts/verify_spatial_browser.py`, `Google Chrome 159.0.8154.58`):**
  - Verified all 11 toolbar buttons and 3 selectors wired in `src/spatial/web/workspace.js` (including `CASE-ID::P1` vs `P1` matching and `onAsync` error handling), invalid-input `#errorBanner`, corner reset & calibration/rectification, independent checkpoint confirmation, wheel zoom, canvas pan (`panX=24, panY=-16`, canonical invariance), evidence marker drag (`du=21.1, dv=14.1`), resize, overlay toggles, SAM3 + manual positioning, pairwise measurement, export selection, case switching, and server restart persistence (`0` console errors, `0` page exceptions).
- **Concurrent Revision Integrity (`src/spatial/service.py`, `tests/test_spatial_persistence.py`):**
  - Atomic `BEGIN IMMEDIATE` draft/status/dependency checks + rectified PNG persistence inside `BEGIN IMMEDIATE` verified across independent SQLite connections (`test_s3_concurrent_same_revision_confirmation_race`, `test_s3_concurrent_competing_drafts_confirmation_race`, `test_s3_concurrent_parent_vs_child_dependency_race`: `8/8` passed).
- **Phase S10 Physical Mock-Scene Validation Protocol (Explicitly Pending):**
  1. Set up a flat tabletop or floor surface with a physical tape measure.
  2. Mark 4 physical calibration corners (known `W × L` in metres/cm), `>= 2` independent validation checkpoints, `>= 2` flat on-plane mock evidence items, and `1` elevated off-plane object.
  3. Capture `>= 5` smartphone photographs from varied angles/tilts (`15°–55°`) including EXIF-rotated shots.
  4. Calibrate, validate checkpoints, project evidence, mark the elevated object off-plane, and compare predicted vs. tape-measured distances blindly.
  5. *(Synthetic pinhole verification does **not** substitute for physical mock-scene validation.)*

---

## 12. Known Limitations & S11.5 Freeze Readiness Checklist (`29/31` PASS, `2/31` PENDING)

- **Explicitly Unsupported:** 3D/volumetric reconstruction (SfM/COLMAP), automatic scale estimation, object height estimation, automatic camera intrinsics/lens-distortion calibration, multi-image panorama stitching / SIFT / ORB / RANSAC, PDF report rendering (Module 6), and Material 3 desktop styling (Module 8).

| # | Gate | Status |
|---|---|---|
| 1 | S0 read-only audit completed (8-EXIF parity, schemas, refs, Tier A/B, packaging) | `[PASS]` |
| 2 | `opencv-python-headless>=4.8.0` declared in `pyproject.toml` `[project.dependencies]` | `[PASS]` |
| 3 | Canonical coordinate dataclasses & explicit pixel-edge/center conversions (`src/spatial/coordinates.py`) | `[PASS]` |
| 4 | All-8-EXIF canonical image loader without double rotation | `[PASS]` |
| 5 | `float64` `four_point` & `multipoint` homography estimation (`method=0` + Hartley-normalized DLT SVD) | `[PASS]` |
| 6 | Correspondence validation (bounds, duplicates, collinearity, concave/bowtie quads, dimensions/aspect ratio) | `[PASS]` |
| 7 | Hartley-normalized condition number, inverse consistency & denominator/horizon checks | `[PASS]` |
| 8 | Fitting residuals (`is_independent_accuracy=False`), `±1 px` sensitivity & multipoint LOO residuals | `[PASS]` |
| 9 | Independent checkpoint evaluation & honest `quality_state` (`unverified`/`warning`/`checkpoint_verified`) | `[PASS]` |
| 10 | Metric-vs-raster separation, `valid_mask`, safe pixel limits/clamping & deterministic PNG rectification | `[PASS]` |
| 11 | Offline S1 geometry & rectification unit tests passing (`8/8` `pytest`) | `[PASS]` |
| 12 | Thin end-to-end canvas prototype (`S2` — `src/spatial/web_server.py`, `src/spatial/web/*`, `4/4` tests) | `[PASS]` |
| 13 | Additive SQLite Migration `3` (`003_spatial_mapping`) with composite FKs & checksum integrity | `[PASS]` |
| 14 | Spatial artifact persistence & `verify_workspace_integrity()` wiring (`diagnose_spatial_integrity`) | `[PASS]` |
| 15 | Hot backup & SHA-256 restore coverage for spatial artifacts | `[PASS]` |
| 16 | Plane calibration lifecycle (`uncalibrated` -> `rectified_unscaled` / `metric_calibrated`, append-only `.R#`) | `[PASS]` |
| 17 | Multi-plane room/surface support & primary analytical plane designation | `[PASS]` |
| 18 | Evidence projection from confirmed `evidence.E#` / detection anchors (never unreviewed auto-promotion) | `[PASS]` |
| 19 | Multi-photo observation reconciliation to one canonical position per `map.E#` | `[PASS]` |
| 20 | Re-calibration / photo-edit stale marking for dependent spatial projections | `[PASS]` |
| 21 | Landmark & measurement overlay rendering without modifying immutable originals | `[PASS]` |
| 22 | Single-plane Draft-07 `map` & `evidence[*].map_ref` export (`refs.py` `"map.E#"` verified) | `[PASS]` |
| 23 | Unscaled `rectified_unscaled` meter-suppression & unconfirmed/stale export exclusion | `[PASS]` |
| 24 | Frozen `tier_a.py` (`A5`, `A7`, `A8`) & `spatial_inconsistency` gate integration | `[PASS]` |
| 25 | `CaseContextPromptBuilder` & `CaseAnalysisService` staleness invalidation on spatial updates | `[PASS]` |
| 26 | Complete localhost Canvas workspace (`python -m src.spatial`, all 11 buttons & 3 selectors wired, real Chrome E2E `0` errors) & zero `src/yolo/*` or `src/analysis/*` edits | `[PASS]` |
| 27 | End-to-end synthetic spatial investigation lifecycle, concurrent `BEGIN IMMEDIATE` revision integrity (`8/8` persistence tests), S9 acceptance (`PASS`), & `--mode boundary` (`PASS`) | `[PASS]` |
| 28 | Full offline test suite passes (`pytest -q`: `349 passed`, exit `0`) | `[PASS]` |
| 29 | `scripts/check_fixtures.py` (`13/13`), `scripts/check_refs.py` (`13/13`), & `docs/SPATIAL_MAPPING_MODULE_HANDOVER.md` synchronized | `[PASS]` |
| 30 | **Phase S10 Physical Mock-Scene Validation** (owner tape-measured mock crime-scene photos) | `[PENDING]` |
| 31 | **Owner-Managed GitHub Actions CI** clean-checkout verification after push | `[PENDING]` |

> **Checklist Reconciliation Note:** Identical 31-gate numbering and `[PASS]`/`[PENDING]` status are maintained across `PROJECT_BRIEF.md` and `docs/SPATIAL_MAPPING_MODULE_HANDOVER.md` (`29/31 [PASS]`, `2/31 [PENDING]`, zero merged requirements).
