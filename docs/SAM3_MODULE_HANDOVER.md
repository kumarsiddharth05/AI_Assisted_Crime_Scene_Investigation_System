# Module 2 Handover Specification — Candidate Detection (`facebook/sam3`), Post-Processing & Evidence Management

**Module Status:** **FROZEN — STEP R2 LIVE-VERIFIED (`CONDITIONAL PASS`)**  
**Freeze / Live Sync Date:** 11 Dec 2026  
**Repository:** `kumarsiddharth05/AI_Assisted_Crime_Scene_Investigation_System`  
**Git Branch / HEAD:** `feature/live-gemini-evaluation` @ `2366061d6b4a7bc183a48923857bccd2aceaa902`  
**Legacy Reference:** [docs/YOLO_MODULE_HANDOVER.md](YOLO_MODULE_HANDOVER.md) (preserved intact for historical YOLOv8 baseline compatibility)

---

## 1. Architecture

Module 2 (`src/yolo/`) is a decoupled, offline-testable computer-vision and evidence-management subsystem:

```text
src/yolo/
├── __init__.py            # Public exports (legacy YOLOv8 + SAM 3 V3–V7)
├── __main__.py            # Deterministic menu CLI (options 1–15, --stub, --sam3-stub)
├── exceptions.py          # YoloModuleError hierarchy (IntegrityError, DetectorError, etc.)
├── models.py              # PhotoRecord, DetectionRun, DetectionCandidate, EvidenceRecord, audit events
├── store.py               # YoloCaseStore: atomic JSON, SHA-256 checks, inference/<run_id>/masks/*.npz
├── detector.py            # Legacy DetectorBackend, StubDetectorBackend, UltralyticsYOLOBackend
├── preview.py             # Pure-stdlib EXIF parser, letterbox reversal, bbox + mask overlay previews
├── vocabulary.py          # Stage V3: 3-layer ForensicVocabulary, ConceptSpec, Colab manifest export
├── postprocess.py         # Stage V4: deterministic 8-step SAM 3 post-processing & geometry utilities
├── sam3_eval.py           # Stage V5: deterministic 1-to-1 GT matching, A/B/C comparator, Markdown report
├── sam3_backend.py        # Stage V6: CPU-isolated SAM3InferenceRequest/Response v1.0, .npz masks, StubSAM3Worker
├── service.py             # Stage Y4–Y5 + V7: YoloDetectionService orchestration & SAM 3 package import
├── exporter.py            # Stage Y6 + V7: Draft-07 case_context projection (zero mask leakage)
└── vocab/
    ├── forensic_vocab_v1.json         # Version 1.0.0 (30 concepts, 8 categories)
    ├── dataset_split_manifest_v1.json # Stratified 7-dev / 20-eval SHA-256 manifest
    └── gt_template_eval_20_v1.json    # Blank 20-photo eval GT template (verified_by_human=false)

scripts/
├── sam3_v3_colab_experiment.py        # Stage V3-B dev-only prompt-experiment runner
├── evaluate_sam3.py                   # Stage V5 CLI evaluator & blank template builder
└── sam3_colab_worker.py               # Stage V6 decoupled Colab/Kaggle GPU worker
```

---

## 2. Model

- **Locked Sole Active Model:** `facebook/sam3` (ADR-12), executed primarily via **Roboflow Serverless SAM 3** (`https://serverless.roboflow.com/sam3/concept_segment`, ADR-13) with Colab/Kaggle (`scripts/sam3_colab_worker.py`) retained as backup.
- **Retired Active Backend:** YOLOv8 (`yolov8n.pt`) is retired as the active detection backend; legacy YOLOv8 cases, `DetectorBackend`, `StubDetectorBackend`, `UltralyticsYOLOBackend`, and `docs/YOLO_MODULE_HANDOVER.md` remain intact for backward compatibility.
- **Archived / Excluded:** Grounding DINO and OWLv2 are archived; multi-model fusion and custom YOLO/SAM training or fine-tuning are excluded.
- **Licensing & Access:** `facebook/sam3` is a gated Hugging Face model requiring accepted license terms and a valid `HF_TOKEN` supplied via environment variable or Colab Secrets (never committed or logged).
- **Dependencies:** Local CPU app requires only Python stdlib + `numpy` + `jsonschema` (plus optional `pillow` for rich previews). Colab/Kaggle GPU worker lazily imports `torch`, `transformers` (`Sam3Model`, `Sam3Processor`), and `PIL`.

---

## 3. Vocabulary

- **Config:** `src/yolo/vocab/forensic_vocab_v1.json` (`configuration_version: "1.0.0"`, `config_sha256()`: `4b744eeb7a980756cfe8ba300c52ccf4854ee05d411f2167d30528438a07cc3e`).
- **Structure:** 30 concepts (`CON_001`–`CON_030`) across 8 categories (`physical_evidence`, `trace_evidence_candidates`, `forensic_equipment`, `personal_belongings`, `documents_and_accessories`, `containers`, `scene_context`, `miscellaneous`).
- **3-Layer Design:**
  - Layer 1 (`default`, 18 concepts): primary physical evidence, trace candidates, forensic equipment, and personal belongings.
  - Layer 2 (`contextual`, 12 concepts): documents/accessories, containers, scene context, miscellaneous (opt-in via `include_contextual=True`).
  - Layer 3 (`custom`): runtime investigator-defined prompts added via `ForensicVocabulary.with_custom_concepts(...)` (`layer="custom"`, `priority="P1"`, immutable base config).
- **Priorities:** `P0=2` (`bloodstain`, `numbered_evidence_marker`), `P1=3` (`disposable_glove`, `knife`, `handgun`), `P2=2` (`shoe_print`, `bullet_casing`), `P3=23`.
- **Forensic Safeguard:** `bloodstain` enforces `display_label: "Suspected bloodstain"`; `ConceptSpec` rejects any display label claiming confirmed chemical/DNA identification.
- **Dataset Split:** `dataset_split_manifest_v1.json` defines a deterministic stratified internal split over the 27 unique SHA-256 photos in `Mock_Crime_Scene_Photos`: `dev=7` (3 Labelled + 4 Unlabelled) and `eval=20` (10 Labelled + 10 Unlabelled), with 0 duplicates.

---

## 4. Post-Processing (`src/yolo/postprocess.py`)

Deterministic 8-step `postprocess_predictions(raw_predictions, vocabulary, config=None)` pipeline:
1. **Structural & Numerical Validation:** Rejects non-finite/out-of-range confidence, invalid image dimensions, inverted/out-of-bounds boxes (clips valid overlapping boxes to `[0, W] x [0, H]`), wrong-shape masks, empty masks (`< min_mask_area_pixels`), full-frame masks (`> max_mask_area_ratio=0.95`), and detached masks (`overlap < min_mask_bbox_overlap=0.05`).
2. **Canonical Label Normalization:** Maps prompts & V3.5 synonyms via `vocabulary.resolve_canonical_label(...)` and attaches priority (`P0`–`P3`).
3. **Class-Specific Confidence Filtering:** Resolves threshold (`config.class_confidence_thresholds` → `ConceptSpec.confidence_threshold` → `default_confidence_threshold=0.25`) without mutating raw `confidence`.
4. **Optional Exclusion Regions:** Suppresses candidates overlapping configured `ExclusionRegion` boxes (`exclusion_region:<id>`); zero automatic border/corner suppression.
5. **Mask Diagnostics:** Computes `mask_area_pixels`, `mask_area_ratio`, and deterministic 4-connected `connected_components` (never auto-merging nearby distinct stains; preserves small valid masks such as 4-pixel bullet casings).
6. **Same-Class Duplicate Suppression:** Sorts by `(-confidence, -box_area, raw_id)` and suppresses only same-`canonical_label` duplicates meeting `box_iou >= 0.50` or `mask_iou >= 0.50` (`duplicate_same_class`, `suppressed_by_raw_id`), preserving 100% of overlapping distinct classes.
7. **Prioritization & Output:** Sorts `retained` by `(priority_rank, -confidence, raw_id)` and `suppressed` by `raw_id`.
8. **Separation:** Machine `processing_status="suppressed"` is strictly separate from investigator `disposition="dismissed"`.

---

## 5. Evaluation

- **Preserved Baseline Reference:** 27-photo / 30-concept / `0.25` det / `0.50` mask / 980-candidate Colab T4 baseline metadata recorded in `forensic_vocab_v1.json`.
- **Evaluation Engine (`src/yolo/sam3_eval.py` & `scripts/evaluate_sam3.py`):** Deterministic 1-to-1 greedy matching at configurable IoU (`0.50` / `0.75`), duplicate accounting, `IgnoreRegion` exclusion, `ambiguous=True` disclosure, support-gated macro averages (`min_class_support=3`), SHA-256 photo-identity enforcement (`IntegrityError`), and A/B/C configuration comparison (`format_evaluation_markdown`).
- **20-Photo Blank Template:** `src/yolo/vocab/gt_template_eval_20_v1.json` contains all 20 `eval` photos with verified SHA-256s, `objects: []`, `ignore_regions: []`, and `verified_by_human: false` (zero fabricated annotations).
- **Pending Owner Step:** Stage V5-B human annotation of `gt_template_eval_20_v1.json` and real SAM 3 prediction scoring remain pending external owner input.

---

## 6. Inference Modes

- **Local CPU Application:** Pure stdlib + NumPy + `httpx` (`RoboflowSAM3Worker`); never imports `torch` or `transformers` (`V6-01`).
- **Primary Live Backend (`RoboflowSAM3Worker`):** Calls `POST https://serverless.roboflow.com/sam3/concept_segment` with `<=16`-concept dynamic batching, pure-Python/NumPy COCO LEB128 RLE decoding (`decode_coco_rle` with `m > 2` delta rule verified bit-exact against `pycocotools`), `batch_checkpoint.json` per-batch resume, and `ROBOFLOW_API_KEY` sanitization/leak guard.
- **Offline Stub (`StubSAM3Worker`):** Verifies photo SHA-256, generates deterministic synthetic `.npz` masks, executes V4 `postprocess_predictions`, and supports `completed`, `interrupted` (`resumable=True`), and `failed` lifecycle simulation.
- **Backup Colab/Kaggle GPU Worker (`scripts/sam3_colab_worker.py`):** Executes `SAM3InferenceRequest` packages on GPU (`fp16` default), supports `--reuse-embeddings` (with safe fallback) and `--resume`, writes explicit `status="failed"` diagnostics if GPU/SAM3 dependencies are missing, and reads `HF_TOKEN` solely from `os.environ` / Colab Secrets.
- **Security:** `_assert_no_secret_leak` blocks `hf_...` token patterns or `HF_TOKEN` values from being written to request/response JSON.

---

## 7. Data Model & Mask Representation

- `DetectionRun` (`src/yolo/models.py`): backward-compatible defaults (`backend_type="yolov8"`, `request_id=None`, `checkpoint_revision=None`, `vocabulary_version=None`, `vocabulary_sha256=None`, `postprocess_version=None`, `postprocess_sha256=None`, `suppressed_count=0`, `inference_dir=None`).
- `DetectionCandidate` (`src/yolo/models.py`): backward-compatible defaults (`canonical_label=None`, `display_label=None`, `source_prompt=None`, `mask_ref=None`, `mask_sha256=None`, `mask_area_pixels=None`, `mask_format=None`, `processing_status="retained"`, `suppression_reason=None`).
- **Separate Mask Storage:** Binary 2D masks are stored atomically as compressed `uint8` `.npz` files (`masks/*.npz`), never embedded in `candidates.json` or `response.json`, and never fabricated for legacy YOLOv8 detections (`verify_candidate_mask_integrity(...)` returns `None`).

---

## 8. Storage & Integrity

Per-case directory layout under `YoloCaseStore`:
- `photos/originals/<photo_id>_original.<ext>` (immutable; SHA-256 verified before request creation, before import, and after preview rendering)
- `photos/previews/<photo_id>_<run_id>_annotated.<ext>`
- `detections/runs.json` & `detections/candidates.json`
- `inference/<run_id>/{configuration,raw_predictions,processed_predictions}.json` & `inference/<run_id>/masks/<raw_id>.npz`
- `evidence/records.json`, `audit/reviews.jsonl`, `audit/evidence_events.jsonl`
- **Hardening:** Atomic temp-file + `os.replace` writes; null-byte (`\0`), drive-letter, absolute-path, and `..` traversal rejection (`IntegrityError`); `(photo_id, request_id)` import idempotency (`duplicate_import_skipped`).

---

## 9. Public Interfaces

- `YoloDetectionService` (`src/yolo/service.py`):
  - `register_photo(...)`, `run_detection(...)` (legacy)
  - `create_sam3_request(case_id, photo_id, ...)`
  - `import_sam3_response(case_id, package_dir, *, generate_preview=True, show_masks=True)`
  - `run_sam3_worker(case_id, photo_id, worker, ...)`
  - `regenerate_preview(case_id, photo_id, *, run_id=None, show_masks=True)`
  - `confirm_detection(...)`, `dismiss_detection(...)`, `correct_review_decision(...)`
  - `promote_detection_to_evidence(...)`, `link_detection_to_evidence(...)`, `link_photo_to_evidence(...)`, `unlink_detection_from_evidence(...)`, `create_manual_evidence(...)`, `update_evidence(...)`
  - `export_case_context(...)`
- CLI (`python -m src.yolo`): options `1`–`15` (`13` = Exit, `14` = Export SAM 3 Inference Request, `15` = Import SAM 3 Response Package), `--stub`, `--sam3-stub`.

---

## 10. Testing

All offline verification checks pass on Python 3.14.0 (Windows 11, CPU-only) with zero GPU, zero `HF_TOKEN`, and zero network calls:
- `python -B -m pytest -q`: **270 passed** (exit `0`), comprising:
  - `tests/test_yolo.py`: 47 passed (legacy YOLOv8 & core Module 2, untouched)
  - `tests/test_vocabulary.py`: 8 passed (Stage V3 vocabulary & 7/20 split manifest)
  - `tests/test_postprocess.py`: 8 passed (Stage V4 deterministic post-processing)
  - `tests/test_sam3_eval.py`: 8 passed (Stage V5 GT evaluation engine & blank template)
  - `tests/test_sam3_backend.py`: 6 passed (Stage V6 inference contract, masks & worker)
  - `tests/test_sam3_integration.py`: 5 passed (Stage V7 end-to-end SAM 3 + Module 1 + legacy coexistence)
  - `tests/test_sam3_regression.py`: 16 passed (Stage V8 all 14 `V8.4` edge cases + CI isolation)
  - `tests/test_roboflow_sam3.py`: 9 passed (Step R1/R2 Roboflow RLE parity, batching, resume & mocked workflow)
  - Module 1 tests (`test_tier_a.py`, `test_pipeline.py`, `test_client.py`, `test_evaluate.py`, `test_workflow.py`): 163 passed
- **Step R2 Controlled Live Roboflow Verification (11 Dec 2026):**
  - Photo: `IMG_001` (`crime-scene-investigation-forensic-people-at-a-murder-scene-police-BGCD58.jpg`, `1300×966`, 30 concepts).
  - HTTP requests / batches: `2` (`batch_count=2`, 16 + 14 concepts, `device="roboflow_api"`).
  - Latency: `30,420.77 ms` end-to-end (`6,403.55 ms` standalone Pillow mask-overlay preview, `"matplotlib" not in sys.modules`).
  - Detections: `83` raw -> `82` retained -> `1` suppressed (`duplicate_same_class`), confidence `0.2520 / 0.4316 / 0.9531` (min/median/max), `"Suspected bloodstain"` display label verified.
  - Integrity & Module 1 bridge: `82/82` `.npz` masks verified, original SHA-256 intact, `0` `ROBOFLOW_API_KEY` hits on disk, Draft-07 `case_context` export (`85` refs, `0` mask keys) + `resolve_ref` + `run_tier_a` + `run_pipeline(tier_a_only=True, write_audit=False)` passed (`status="success"`).
- `python -B scripts/check_fixtures.py`: **13/13 fixtures valid** (exit `0`).
- `python -B scripts/check_refs.py`: **13/13 refs resolved** (exit `0`).

---

## 11. Integration

- **Frozen Module 1 (`src/analysis/`, `src/llm/`, `src/workflow/`):** `export_case_context(...)` emits `canonical_label or class_name`, validates Draft-07 against `schemas/case_context.schema.json`, and never emits `mask_ref`, `mask_sha256`, or raw mask arrays. Verified with `resolve_ref`, `run_tier_a`, and `run_pipeline(..., tier_a_only=True, write_audit=False)`.
- **Module 3 (OpenCV Planar Spatial Mapping) Handoff Contract:** Module 3 consumes immutable `PhotoRecord` originals, display-oriented dimensions (`prepare_image_metadata`), validated original-pixel `bbox_xyxy`, optional SHA-256-verified `.npz` masks (`load_candidate_mask`), and confirmed `EvidenceRecord` entries. **Boundary:** SAM 3 masks and pixel coordinates are NOT real-world metric measurements; metric mapping belongs strictly to Module 3 homography rectification.

---

## 12. Known Limitations & Explicitly Deferred Items

1. **Deferred — `V3-B2` Optional Colab Prompt-Wording Sweep:** Deferred to maintain the Dec 20 schedule; `forensic_vocab_v1.json` + `sam3_v3_colab_experiment.py` are ready to run anytime.
2. **Owner-Pending — `V5-B` 20-Photo Human Ground-Truth Annotation & Scoring:** `gt_template_eval_20_v1.json` is blank (`verified_by_human: false`) awaiting human annotations and real SAM 3 scoring via `scripts/evaluate_sam3.py`.
3. **Owner-Pending — `V8.6` Live Colab GPU Worker Smoke Test:** `scripts/sam3_colab_worker.py` has not yet been executed on a live Colab T4 GPU with `facebook/sam3` weights; offline `StubSAM3Worker` and `--help` are verified.
4. **Deferred — `V6.7` Image-Embedding Reuse Benchmark:** Safe capability check & fallback implemented in `scripts/sam3_colab_worker.py`; GPU speed/VRAM benchmarking deferred until Colab run.
5. **Domain Constraints:** SAM 3 cannot chemically identify blood/DNA (`"Suspected bloodstain"` only); local CPU inference for `facebook/sam3` is impractical, so GPU execution is offloaded to Colab/Kaggle.

---

## 13. Setup & Reproduction Guide

- **Local Offline Verification:**
  ```powershell
  python -B -m pytest -q
  python -B scripts/check_fixtures.py
  python -B scripts/check_refs.py
  ```
- **Colab GPU Worker → Local Import Workflow:**
  1. Export request package locally via `python -m src.yolo` (option `14`) or `service.create_sam3_request(...)`.
  2. In Colab (with `HF_TOKEN` in Colab Secrets):
     ```bash
     python scripts/sam3_colab_worker.py \
       --request /path/to/req_pkg \
       --photos-dir /path/to/case_dir \
       --output-dir /path/to/resp_pkg \
       --precision fp16
     ```
  3. Import response package locally via `python -m src.yolo` (option `15`) or `service.import_sam3_response(...)`.

---

## 14. Repository State

- **Branch:** `feature/live-gemini-evaluation`
- **HEAD Commit SHA:** `2366061d6b4a7bc183a48923857bccd2aceaa902`
- **Frozen Module 1 & Legacy Handover:** Untouched (`docs/LLM_MODULE_HANDOVER.md`, `docs/YOLO_MODULE_HANDOVER.md`, `src/analysis/*`, `src/llm/*`, `src/workflow/*`, `schemas/*`, `cases/*`).

---

## 15. `V9.2` Freeze Checklist & Verdict

| # | Criterion | Status |
|---|---|---|
| 1 | `facebook/sam3` locked as sole active Module 2 model (ADR-12) | **VERIFIED** |
| 2 | Legacy YOLOv8 compatibility & `docs/YOLO_MODULE_HANDOVER.md` preserved | **VERIFIED** |
| 3 | Versioned 3-layer `forensic_vocab_v1.json` (`config_sha256` verified) | **VERIFIED** |
| 4 | `"Suspected bloodstain"` chemical-claim guard enforced | **VERIFIED** |
| 5 | Deterministic 7-dev / 20-eval split manifest (`dataset_split_manifest_v1.json`) | **VERIFIED** |
| 6 | Optional Colab prompt-wording sweep (`V3-B2`) | **DEFERRED (Schedule-Preserving)** |
| 7 | Deterministic 8-step post-processing (`src/yolo/postprocess.py`, V4-01–V4-10) | **VERIFIED** |
| 8 | Deterministic GT evaluation engine & blank 20-photo template (`gt_template_eval_20_v1.json`) | **VERIFIED** |
| 9 | 20-photo human GT annotation & real prediction scoring (`V5-B`) | **DEFERRED / OWNER-PENDING** |
| 10 | CPU-isolated request/response v1.0 contract & `.npz` mask SHA-256 (`sam3_backend.py`) | **VERIFIED** |
| 11 | Secret-leak guard (`hf_...` / `HF_TOKEN`) & path-traversal/null-byte protection | **VERIFIED** |
| 12 | Live Colab GPU worker-package round-trip smoke test (`V8.6`) | **DEFERRED / OWNER-PENDING** |
| 13 | Mask-overlay previews, idempotent import, Draft-07 zero-mask-leakage export | **VERIFIED** |
| 14 | All 14 `V8.4` edge cases + 261-test offline suite + 13/13 fixtures/refs green | **VERIFIED** |
| 15 | Complete handover specification (`docs/SAM3_MODULE_HANDOVER.md`) & governance sync | **VERIFIED** |

**`FREEZE READINESS: CONDITIONAL PASS`**  
*(Upgradeable to unconditional `PASS` upon completing the 1-photo Colab GPU worker smoke test (`V8.6`) and 20-photo human GT scoring (`V5-B`) with zero code changes required.)*
