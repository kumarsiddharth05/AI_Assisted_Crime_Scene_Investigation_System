"""Detection orchestration service and candidate lifecycle management for Module 2 (YOLO)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any, Literal
import uuid

from src.yolo.detector import DetectorBackend, DetectorConfig
from src.yolo.exceptions import (
    DetectorDependencyError,
    DetectorError,
    IntegrityError,
    InvalidTransitionError,
    RecordNotFoundError,
)
from src.yolo.exporter import ExportResult, export_case_context as _export_case_context
from src.yolo.models import (
    DetectionCandidate,
    DetectionRun,
    EvidenceEvent,
    EvidenceRecord,
    PhotoRecord,
    ReviewEvent,
)
from src.yolo.postprocess import ExclusionRegion, PostProcessConfig
from src.yolo.preview import (
    PreviewResult,
    normalize_bbox_xyxy,
    prepare_image_metadata,
    render_annotated_preview,
    validate_and_clip_bbox,
)
from src.yolo.sam3_backend import (
    RoboflowConfig,
    RoboflowSAM3Worker,
    SAM3InferenceRequest,
    SAM3WorkerBackend,
    build_inference_request,
    validate_response_package,
    write_request_package,
)
from src.yolo.store import YoloCaseStore
from src.yolo.vocabulary import ForensicVocabulary, load_vocabulary


@dataclass
class DetectionRunResult:
    """Result bundle returned by YoloDetectionService.run_detection."""

    run: DetectionRun
    photo: PhotoRecord
    candidates: list[DetectionCandidate]
    preview: PreviewResult | None
    warnings: list[str]


class YoloDetectionService:
    """Orchestrates immutable photo ingestion, integrity checks, YOLO inference, and preview rendering."""

    def __init__(
        self,
        store: YoloCaseStore,
        detector: DetectorBackend,
        *,
        default_config: DetectorConfig | None = None,
        _pil_loader: Any = None,
    ) -> None:
        self.store = store
        self.detector = detector
        self.default_config = default_config or DetectorConfig()
        self._pil_loader = _pil_loader

    def register_photo(
        self,
        case_id: str,
        source_path: Path | str,
        *,
        ingested_by: str = "investigator_01",
        room: str | None = None,
        allow_duplicate_bytes: bool = False,
    ) -> PhotoRecord:
        """Ingests a photo into immutable case storage."""
        return self.store.ingest_photo(
            case_id,
            source_path=source_path,
            ingested_by=ingested_by,
            room=room,
            allow_duplicate_bytes=allow_duplicate_bytes,
        )

    def _build_preview_rel_path(self, photo: PhotoRecord, run_id: str, candidate_count: int) -> str:
        if candidate_count == 0:
            ext = Path(photo.original_path).suffix or ".png"
        else:
            ext = ".png"
        return f"photos/previews/{photo.photo_id}_{run_id}_annotated{ext}"

    def run_detection(
        self,
        case_id: str,
        photo_id: str,
        *,
        config: DetectorConfig | None = None,
        generate_preview: bool = True,
    ) -> DetectionRunResult:
        """Runs candidate detection on a registered photo, persisting run provenance, candidates, and preview."""
        photo = self.store.get_photo(case_id, photo_id)

        if not self.store.verify_photo_integrity(case_id, photo.photo_id):
            raise IntegrityError(
                f"Integrity verification failed for photo '{photo.photo_id}' in case '{case_id}'; inference aborted."
            )

        cfg = config or self.default_config
        case_dir = self.store._get_case_dir(case_id)
        original_abs_path = case_dir / photo.original_path

        meta = prepare_image_metadata(original_abs_path, target_size=cfg.image_size)
        run_id = self.store.allocate_run_id(case_id)

        try:
            output = self.detector.detect(original_abs_path, cfg)
        except (DetectorDependencyError, DetectorError) as exc:
            failed_run = DetectionRun(
                run_id=run_id,
                photo_id=photo.photo_id,
                case_id=case_id,
                model_name=getattr(self.detector, "model_name", cfg.model_name),
                model_version=getattr(
                    self.detector,
                    "model_version",
                    getattr(self.detector, "_model_version", "unknown"),
                ),
                weights_identifier=getattr(
                    self.detector,
                    "weights_identifier",
                    getattr(self.detector, "_weights_identifier", cfg.model_name),
                ),
                confidence_threshold=cfg.confidence_threshold,
                iou_threshold=cfg.iou_threshold,
                image_size=cfg.image_size,
                device=getattr(self.detector, "_device_resolved", cfg.device),
                executed_at=datetime.now(timezone.utc).isoformat(),
                status="failed",
                error_message=str(exc),
            )
            self.store.save_detection_run(case_id, failed_run)
            raise
        except Exception as exc:
            failed_run = DetectionRun(
                run_id=run_id,
                photo_id=photo.photo_id,
                case_id=case_id,
                model_name=getattr(self.detector, "model_name", cfg.model_name),
                model_version=getattr(
                    self.detector,
                    "model_version",
                    getattr(self.detector, "_model_version", "unknown"),
                ),
                weights_identifier=getattr(
                    self.detector,
                    "weights_identifier",
                    getattr(self.detector, "_weights_identifier", cfg.model_name),
                ),
                confidence_threshold=cfg.confidence_threshold,
                iou_threshold=cfg.iou_threshold,
                image_size=cfg.image_size,
                device=getattr(self.detector, "_device_resolved", cfg.device),
                executed_at=datetime.now(timezone.utc).isoformat(),
                status="failed",
                error_message=str(exc),
            )
            self.store.save_detection_run(case_id, failed_run)
            raise DetectorError(f"Unexpected detection failure on '{photo.photo_id}': {exc}") from exc

        warnings: list[str] = []
        new_candidates: list[DetectionCandidate] = []

        for pred in output.predictions:
            try:
                clipped_bbox = validate_and_clip_bbox(
                    pred.bbox_xyxy,
                    meta.display_width,
                    meta.display_height,
                )
            except (ValueError, DetectorError) as err:
                warnings.append(
                    f"Skipped out-of-bounds/zero-area prediction '{pred.class_name}' "
                    f"(conf={pred.confidence:.3f}, bbox={pred.bbox_xyxy}): {err}"
                )
                continue

            det_id, det_ref = self.store.allocate_detection_ref(case_id, photo.photo_id)
            norm_bbox = normalize_bbox_xyxy(clipped_bbox, meta.display_width, meta.display_height)

            candidate = DetectionCandidate(
                det_id=det_id,
                ref=det_ref,
                photo_id=photo.photo_id,
                run_id=run_id,
                class_id=pred.class_id,
                class_name=pred.class_name,
                confidence=pred.confidence,
                bbox_xyxy=clipped_bbox,
                image_width=meta.display_width,
                image_height=meta.display_height,
                normalized_bbox_xyxy=norm_bbox,
                disposition="unreviewed",
                dismissal_reason=None,
            )
            new_candidates.append(candidate)

        self.store.save_candidates(case_id, new_candidates)

        preview_result: PreviewResult | None = None
        rel_preview_path: str | None = None
        if generate_preview:
            rel_preview_path = self._build_preview_rel_path(photo, run_id, len(new_candidates))
            preview_abs_path = case_dir / rel_preview_path
            preview_result = render_annotated_preview(
                original_abs_path,
                preview_abs_path,
                new_candidates,
                exif_orientation=photo.exif_orientation,
                _pil_loader=self._pil_loader,
            )

        if output.truncation_warning:
            warnings.append(output.truncation_warning)

        completed_run = DetectionRun(
            run_id=run_id,
            photo_id=photo.photo_id,
            case_id=case_id,
            model_name=output.provenance.model_name,
            model_version=output.provenance.model_version,
            weights_identifier=output.provenance.weights_identifier,
            confidence_threshold=output.provenance.confidence_threshold,
            iou_threshold=output.provenance.iou_threshold,
            image_size=output.provenance.image_size,
            device=output.provenance.device_resolved,
            executed_at=datetime.now(timezone.utc).isoformat(),
            status="completed",
            truncated=output.truncated,
            truncation_warning=output.truncation_warning,
            preview_path=rel_preview_path,
        )
        self.store.save_detection_run(case_id, completed_run)

        return DetectionRunResult(
            run=completed_run,
            photo=photo,
            candidates=new_candidates,
            preview=preview_result,
            warnings=warnings,
        )

    def list_photos(self, case_id: str) -> list[PhotoRecord]:
        return self.store.list_photos(case_id)

    def list_detection_runs(self, case_id: str, photo_id: str | None = None) -> list[DetectionRun]:
        runs = self.store.list_detection_runs(case_id)
        if photo_id is not None:
            runs = [r for r in runs if r.photo_id == photo_id]
        return runs

    def list_candidates(
        self,
        case_id: str,
        *,
        photo_id: str | None = None,
        run_id: str | None = None,
        disposition: str | None = None,
    ) -> list[DetectionCandidate]:
        cands = self.store.list_candidates(case_id, photo_id=photo_id, run_id=run_id)
        if disposition is not None:
            cands = [c for c in cands if c.disposition == disposition]
        return cands

    def verify_case_photo_integrity(self, case_id: str) -> dict[str, bool]:
        photos = self.store.list_photos(case_id)
        return {p.photo_id: self.store.verify_photo_integrity(case_id, p.photo_id) for p in photos}

    def regenerate_preview(
        self,
        case_id: str,
        photo_id: str,
        *,
        run_id: str | None = None,
        show_masks: bool = True,
    ) -> PreviewResult:
        """Re-renders a fresh annotated preview from the immutable original for the specified or latest completed run."""
        photo = self.store.get_photo(case_id, photo_id)
        if not self.store.verify_photo_integrity(case_id, photo.photo_id):
            raise IntegrityError(
                f"Integrity verification failed for photo '{photo.photo_id}' in case '{case_id}'; preview aborted."
            )

        completed_runs = [
            r
            for r in self.store.list_detection_runs(case_id)
            if r.photo_id == photo.photo_id and r.status == "completed"
        ]
        if run_id is not None:
            matching = [r for r in completed_runs if r.run_id == run_id]
            if not matching:
                raise RecordNotFoundError(
                    f"Completed detection run '{run_id}' for photo '{photo.photo_id}' not found in case '{case_id}'"
                )
            target_run = matching[0]
        else:
            if not completed_runs:
                raise RecordNotFoundError(
                    f"No completed detection runs found for photo '{photo.photo_id}' in case '{case_id}'"
                )
            target_run = completed_runs[-1]

        cands = self.store.list_candidates(case_id, photo_id=photo.photo_id, run_id=target_run.run_id)
        case_dir = self.store._get_case_dir(case_id)
        original_abs_path = case_dir / photo.original_path

        masks_by_ref: dict[str, Any] = {}
        if show_masks:
            for c in cands:
                if c.mask_ref is not None:
                    loaded_m = self.store.load_candidate_mask(case_id, c.ref, verify_sha256=True)
                    if loaded_m is not None:
                        masks_by_ref[c.ref] = loaded_m

        rel_preview_path = target_run.preview_path or self._build_preview_rel_path(
            photo, target_run.run_id, len(cands)
        )
        preview_abs_path = case_dir / rel_preview_path

        result = render_annotated_preview(
            original_abs_path,
            preview_abs_path,
            cands,
            exif_orientation=photo.exif_orientation,
            _pil_loader=self._pil_loader,
            masks_by_ref=masks_by_ref or None,
            show_masks=show_masks,
        )

        if target_run.preview_path is None:
            updated_run = DetectionRun(
                run_id=target_run.run_id,
                photo_id=target_run.photo_id,
                case_id=target_run.case_id,
                model_name=target_run.model_name,
                model_version=target_run.model_version,
                weights_identifier=target_run.weights_identifier,
                confidence_threshold=target_run.confidence_threshold,
                iou_threshold=target_run.iou_threshold,
                image_size=target_run.image_size,
                device=target_run.device,
                executed_at=target_run.executed_at,
                status=target_run.status,
                truncated=target_run.truncated,
                truncation_warning=target_run.truncation_warning,
                error_message=target_run.error_message,
                preview_path=rel_preview_path,
                backend_type=target_run.backend_type,
                request_id=target_run.request_id,
                checkpoint_revision=target_run.checkpoint_revision,
                vocabulary_version=target_run.vocabulary_version,
                vocabulary_sha256=target_run.vocabulary_sha256,
                postprocess_version=target_run.postprocess_version,
                postprocess_sha256=target_run.postprocess_sha256,
                suppressed_count=target_run.suppressed_count,
                inference_dir=target_run.inference_dir,
            )
            self.store.save_detection_run(case_id, updated_run)

        return result


    # --------------------------------------------------------------------------
    # Stage Y5: Investigator Review Transitions
    # --------------------------------------------------------------------------

    def confirm_detection(
        self,
        case_id: str,
        detection_ref: str,
        *,
        reviewer_id: str = "investigator_01",
        regenerate_preview: bool = False,
    ) -> tuple[DetectionCandidate, ReviewEvent]:
        """Confirms an unreviewed detection candidate and appends an audit ReviewEvent."""
        candidate = self.store.get_candidate(case_id, detection_ref)
        if candidate.disposition != "unreviewed":
            raise InvalidTransitionError(
                f"Cannot confirm detection '{candidate.ref}': current disposition is '{candidate.disposition}' (expected 'unreviewed')."
            )

        updated = self.store.update_candidate_disposition(
            case_id,
            candidate.ref,
            "confirmed",
            dismissal_reason=None,
            reviewer_id=reviewer_id,
        )
        if regenerate_preview:
            self.regenerate_preview(case_id, candidate.photo_id, run_id=candidate.run_id)
        rev_event = self.store.list_review_events(case_id, detection_ref=candidate.ref)[-1]
        return updated, rev_event

    def dismiss_detection(
        self,
        case_id: str,
        detection_ref: str,
        reason: str,
        *,
        reviewer_id: str = "investigator_01",
        regenerate_preview: bool = False,
    ) -> tuple[DetectionCandidate, ReviewEvent]:
        """Dismisses an unreviewed detection candidate with a mandatory non-empty reason."""
        candidate = self.store.get_candidate(case_id, detection_ref)
        if candidate.disposition != "unreviewed":
            raise InvalidTransitionError(
                f"Cannot dismiss detection '{candidate.ref}': current disposition is '{candidate.disposition}' (expected 'unreviewed')."
            )
        if not reason or not isinstance(reason, str) or not reason.strip():
            raise InvalidTransitionError("Dismissal reason must be non-empty.")

        updated = self.store.update_candidate_disposition(
            case_id,
            candidate.ref,
            "dismissed",
            dismissal_reason=reason.strip(),
            reviewer_id=reviewer_id,
        )
        if regenerate_preview:
            self.regenerate_preview(case_id, candidate.photo_id, run_id=candidate.run_id)
        rev_event = self.store.list_review_events(case_id, detection_ref=candidate.ref)[-1]
        return updated, rev_event

    def correct_review_decision(
        self,
        case_id: str,
        detection_ref: str,
        new_disposition: str,
        *,
        reason: str | None = None,
        reviewer_id: str = "investigator_01",
        regenerate_preview: bool = False,
    ) -> tuple[DetectionCandidate, ReviewEvent]:
        """Applies a controlled superseding review correction (confirmed <-> dismissed) with append-only audit."""
        candidate = self.store.get_candidate(case_id, detection_ref)
        if candidate.disposition == "unreviewed":
            raise InvalidTransitionError(
                f"Cannot correct unreviewed detection '{candidate.ref}'; use confirm_detection or dismiss_detection."
            )
        if new_disposition not in ("confirmed", "dismissed"):
            raise InvalidTransitionError(
                f"Invalid correction disposition '{new_disposition}'; expected 'confirmed' or 'dismissed'."
            )
        if new_disposition == candidate.disposition:
            raise InvalidTransitionError(
                f"Detection '{candidate.ref}' already has disposition '{candidate.disposition}'."
            )

        clean_reason = reason.strip() if isinstance(reason, str) and reason.strip() else None
        if new_disposition == "dismissed":
            if not clean_reason:
                raise InvalidTransitionError("A non-empty reason is required when correcting disposition to 'dismissed'.")
            linked_ev = [ev.ref for ev in self.store.list_evidence(case_id) if candidate.ref in ev.det_refs]
            if linked_ev:
                raise InvalidTransitionError(
                    f"Cannot dismiss detection '{candidate.ref}' while linked to evidence {linked_ev}; unlink it first."
                )

        updated = DetectionCandidate(
            det_id=candidate.det_id,
            ref=candidate.ref,
            photo_id=candidate.photo_id,
            run_id=candidate.run_id,
            class_id=candidate.class_id,
            class_name=candidate.class_name,
            confidence=candidate.confidence,
            bbox_xyxy=candidate.bbox_xyxy,
            image_width=candidate.image_width,
            image_height=candidate.image_height,
            normalized_bbox_xyxy=candidate.normalized_bbox_xyxy,
            disposition=new_disposition,  # type: ignore[arg-type]
            dismissal_reason=clean_reason if new_disposition == "dismissed" else None,
            canonical_label=candidate.canonical_label,
            display_label=candidate.display_label,
            source_prompt=candidate.source_prompt,
            mask_ref=candidate.mask_ref,
            mask_sha256=candidate.mask_sha256,
            mask_area_pixels=candidate.mask_area_pixels,
            mask_format=candidate.mask_format,
            processing_status=candidate.processing_status,
            suppression_reason=candidate.suppression_reason,
        )
        self.store.save_candidates(case_id, [updated])

        state = self.store._load_module_state(case_id)
        event_id = self.store._allocate_review_event_id(state)
        self.store._save_module_state(case_id, state)

        rev_event = ReviewEvent(
            event_id=event_id,
            case_id=case_id,
            detection_ref=candidate.ref,
            action="corrected",
            previous_disposition=candidate.disposition,
            resulting_disposition=new_disposition,  # type: ignore[arg-type]
            reviewer_id=reviewer_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            reason=clean_reason,
        )
        self.store.append_review_event(case_id, rev_event)

        if regenerate_preview:
            self.regenerate_preview(case_id, candidate.photo_id, run_id=candidate.run_id)
        return updated, rev_event

    def list_review_history(
        self,
        case_id: str,
        *,
        detection_ref: str | None = None,
    ) -> list[ReviewEvent]:
        return self.store.list_review_events(case_id, detection_ref=detection_ref)

    # --------------------------------------------------------------------------
    # Stage Y5: Evidence Management & Multi-Photo / Multi-Detection Linking
    # --------------------------------------------------------------------------

    def _persist_updated_evidence(
        self,
        case_id: str,
        evidence: EvidenceRecord,
        action: Literal["created", "updated", "linked_photo", "linked_detection", "unlinked_detection"],
        actor_id: str,
        details: dict[str, Any],
    ) -> EvidenceEvent:
        case_dir = self.store._get_case_dir(case_id)
        evidence_path = case_dir / "evidence" / "records.json"
        raw_list = self.store._read_json(evidence_path, default=[])
        by_ref = {e["ref"]: e for e in raw_list}
        by_ref[evidence.ref] = evidence.to_dict()
        self.store._atomic_write_json(evidence_path, list(by_ref.values()))

        state = self.store._load_module_state(case_id)
        evd_id = self.store._allocate_evidence_event_id(state)
        self.store._save_module_state(case_id, state)

        event = EvidenceEvent(
            event_id=evd_id,
            case_id=case_id,
            evidence_ref=evidence.ref,
            action=action,
            actor_id=actor_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            details=details,
        )
        self.store.append_evidence_event(case_id, event)
        return event

    def promote_detection_to_evidence(
        self,
        case_id: str,
        detection_ref: str,
        *,
        label: str | None = None,
        description: str = "",
        created_by: str = "investigator_01",
        evidence_id: str | None = None,
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Promotes a confirmed detection into a new EvidenceRecord or links it to an existing one."""
        candidate = self.store.get_candidate(case_id, detection_ref)
        if candidate.disposition != "confirmed":
            raise InvalidTransitionError(
                f"Only 'confirmed' detections can be promoted to evidence; '{candidate.ref}' is '{candidate.disposition}'."
            )

        if evidence_id is not None:
            return self.link_detection_to_evidence(
                case_id,
                evidence_id,
                candidate.ref,
                actor_id=created_by,
            )

        existing_links = [ev.ref for ev in self.store.list_evidence(case_id) if candidate.ref in ev.det_refs]
        if existing_links:
            raise InvalidTransitionError(
                f"Detection '{candidate.ref}' is already linked to evidence {existing_links}; pass evidence_id to link explicitly."
            )

        resolved_label = (label if label is not None else candidate.class_name).strip()
        if not resolved_label:
            raise ValueError("Evidence label must be a non-empty string.")

        ev_id, ev_ref = self.store.allocate_evidence_id(case_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        record = EvidenceRecord(
            evidence_id=ev_id,
            ref=ev_ref,
            case_id=case_id,
            label=resolved_label,
            description=description,
            creation_source="detection_promoted",
            photo_refs=[f"photos.{candidate.photo_id}"],
            det_refs=[candidate.ref],
            created_by=created_by,
            created_at=now_iso,
            updated_at=now_iso,
        )
        self.store.save_evidence(case_id, record, actor_id=created_by)
        event = self.store.list_evidence_events(case_id, evidence_ref=record.ref)[-1]
        return record, event

    def link_detection_to_evidence(
        self,
        case_id: str,
        evidence_id: str,
        detection_ref: str,
        *,
        actor_id: str = "investigator_01",
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Links an additional confirmed detection to an existing EvidenceRecord."""
        evidence = self.store.get_evidence(case_id, evidence_id)
        candidate = self.store.get_candidate(case_id, detection_ref)
        if candidate.disposition != "confirmed":
            raise InvalidTransitionError(
                f"Only 'confirmed' detections can be linked to evidence; '{candidate.ref}' is '{candidate.disposition}'."
            )
        if candidate.ref in evidence.det_refs:
            raise InvalidTransitionError(
                f"Detection '{candidate.ref}' is already linked to evidence '{evidence.ref}'."
            )

        photo_ref = f"photos.{candidate.photo_id}"
        new_det_refs = [*evidence.det_refs, candidate.ref]
        new_photo_refs = (
            list(evidence.photo_refs)
            if photo_ref in evidence.photo_refs
            else [*evidence.photo_refs, photo_ref]
        )

        updated = EvidenceRecord(
            evidence_id=evidence.evidence_id,
            ref=evidence.ref,
            case_id=evidence.case_id,
            label=evidence.label,
            description=evidence.description,
            creation_source=evidence.creation_source,
            photo_refs=new_photo_refs,
            det_refs=new_det_refs,
            created_by=evidence.created_by,
            created_at=evidence.created_at,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        event = self._persist_updated_evidence(
            case_id,
            updated,
            "linked_detection",
            actor_id,
            {"detection_ref": candidate.ref, "photo_ref": photo_ref},
        )
        return updated, event

    def link_photo_to_evidence(
        self,
        case_id: str,
        evidence_id: str,
        photo_id_or_ref: str,
        *,
        actor_id: str = "investigator_01",
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Links a registered photo to an existing EvidenceRecord."""
        evidence = self.store.get_evidence(case_id, evidence_id)
        photo = self.store.get_photo(case_id, photo_id_or_ref)
        if photo.ref in evidence.photo_refs:
            raise InvalidTransitionError(
                f"Photo '{photo.ref}' is already linked to evidence '{evidence.ref}'."
            )

        updated = EvidenceRecord(
            evidence_id=evidence.evidence_id,
            ref=evidence.ref,
            case_id=evidence.case_id,
            label=evidence.label,
            description=evidence.description,
            creation_source=evidence.creation_source,
            photo_refs=[*evidence.photo_refs, photo.ref],
            det_refs=list(evidence.det_refs),
            created_by=evidence.created_by,
            created_at=evidence.created_at,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        event = self._persist_updated_evidence(
            case_id,
            updated,
            "linked_photo",
            actor_id,
            {"photo_ref": photo.ref},
        )
        return updated, event

    def unlink_detection_from_evidence(
        self,
        case_id: str,
        evidence_id: str,
        detection_ref: str,
        *,
        reason: str,
        actor_id: str = "investigator_01",
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Unlinks a detection from an EvidenceRecord with a mandatory audit reason."""
        if not reason or not isinstance(reason, str) or not reason.strip():
            raise InvalidTransitionError("A non-empty reason is required when unlinking a detection from evidence.")
        evidence = self.store.get_evidence(case_id, evidence_id)
        if detection_ref not in evidence.det_refs:
            raise InvalidTransitionError(
                f"Detection '{detection_ref}' is not linked to evidence '{evidence.ref}'."
            )

        new_det_refs = [ref for ref in evidence.det_refs if ref != detection_ref]
        updated = EvidenceRecord(
            evidence_id=evidence.evidence_id,
            ref=evidence.ref,
            case_id=evidence.case_id,
            label=evidence.label,
            description=evidence.description,
            creation_source=evidence.creation_source,
            photo_refs=list(evidence.photo_refs),
            det_refs=new_det_refs,
            created_by=evidence.created_by,
            created_at=evidence.created_at,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        event = self._persist_updated_evidence(
            case_id,
            updated,
            "unlinked_detection",
            actor_id,
            {"detection_ref": detection_ref, "reason": reason.strip()},
        )
        return updated, event

    def create_manual_evidence(
        self,
        case_id: str,
        label: str,
        description: str = "",
        *,
        photo_refs: list[str] | None = None,
        created_by: str = "investigator_01",
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Creates an investigator-authored manual EvidenceRecord without requiring YOLO detections."""
        if not label or not isinstance(label, str) or not label.strip():
            raise ValueError("Evidence label must be a non-empty string.")

        normalized_photo_refs: list[str] = []
        seen: set[str] = set()
        for p_ref in (photo_refs or []):
            photo = self.store.get_photo(case_id, p_ref)
            if photo.ref not in seen:
                seen.add(photo.ref)
                normalized_photo_refs.append(photo.ref)

        ev_id, ev_ref = self.store.allocate_evidence_id(case_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        record = EvidenceRecord(
            evidence_id=ev_id,
            ref=ev_ref,
            case_id=case_id,
            label=label.strip(),
            description=description,
            creation_source="manual",
            photo_refs=normalized_photo_refs,
            det_refs=[],
            created_by=created_by,
            created_at=now_iso,
            updated_at=now_iso,
        )
        self.store.save_evidence(case_id, record, actor_id=created_by)
        event = self.store.list_evidence_events(case_id, evidence_ref=record.ref)[-1]
        return record, event

    def update_evidence(
        self,
        case_id: str,
        evidence_id: str,
        *,
        label: str | None = None,
        description: str | None = None,
        actor_id: str = "investigator_01",
    ) -> tuple[EvidenceRecord, EvidenceEvent]:
        """Updates label and/or description of an existing EvidenceRecord with audit logging."""
        if label is None and description is None:
            raise ValueError("At least one of label or description must be provided.")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Evidence label must be a non-empty string.")

        evidence = self.store.get_evidence(case_id, evidence_id)
        previous = {"label": evidence.label, "description": evidence.description}
        new_label = label.strip() if label is not None else evidence.label
        new_description = description if description is not None else evidence.description

        updated = EvidenceRecord(
            evidence_id=evidence.evidence_id,
            ref=evidence.ref,
            case_id=evidence.case_id,
            label=new_label,
            description=new_description,
            creation_source=evidence.creation_source,
            photo_refs=list(evidence.photo_refs),
            det_refs=list(evidence.det_refs),
            created_by=evidence.created_by,
            created_at=evidence.created_at,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        event = self._persist_updated_evidence(
            case_id,
            updated,
            "updated",
            actor_id,
            {"previous": previous, "updated": {"label": new_label, "description": new_description}},
        )
        return updated, event

    def get_evidence(self, case_id: str, evidence_id: str) -> EvidenceRecord:
        return self.store.get_evidence(case_id, evidence_id)

    def list_evidence(self, case_id: str) -> list[EvidenceRecord]:
        return self.store.list_evidence(case_id)

    def list_evidence_history(
        self,
        case_id: str,
        *,
        evidence_ref: str | None = None,
    ) -> list[EvidenceEvent]:
        return self.store.list_evidence_events(case_id, evidence_ref=evidence_ref)


    # --------------------------------------------------------------------------
    # Stage V7: SAM 3 Request, Package Import & Worker Execution
    # --------------------------------------------------------------------------

    def create_sam3_request(
        self,
        case_id: str,
        photo_id: str,
        *,
        vocabulary: ForensicVocabulary | None = None,
        postprocess_config: PostProcessConfig | None = None,
        custom_prompts: list[str] | None = None,
        include_contextual: bool = False,
        exclusion_regions: list[ExclusionRegion] | None = None,
        output_dir: Path | str | None = None,
    ) -> tuple[SAM3InferenceRequest, Path | None]:
        """Build (and optionally write) a SHA-256-verified SAM 3 inference request package."""
        photo = self.store.get_photo(case_id, photo_id)
        if not self.store.verify_photo_integrity(case_id, photo.photo_id):
            raise IntegrityError(
                f"Integrity verification failed for photo '{photo.photo_id}' in case '{case_id}'; request aborted."
            )

        case_dir = self.store._get_case_dir(case_id)
        meta = prepare_image_metadata(case_dir / photo.original_path)

        vocab = vocabulary or load_vocabulary()
        if custom_prompts:
            vocab = vocab.with_custom_concepts(custom_prompts)

        pp_cfg = postprocess_config or PostProcessConfig()
        if exclusion_regions:
            pp_cfg = PostProcessConfig(
                configuration_version=pp_cfg.configuration_version,
                default_confidence_threshold=pp_cfg.default_confidence_threshold,
                class_confidence_thresholds=dict(pp_cfg.class_confidence_thresholds),
                box_iou_threshold=pp_cfg.box_iou_threshold,
                mask_iou_threshold=pp_cfg.mask_iou_threshold,
                min_mask_area_pixels=pp_cfg.min_mask_area_pixels,
                max_mask_area_ratio=pp_cfg.max_mask_area_ratio,
                min_mask_bbox_overlap=pp_cfg.min_mask_bbox_overlap,
                exclusion_regions=tuple(exclusion_regions),
            )

        req_id = f"REQ_{photo.photo_id}_{uuid.uuid4().hex[:8]}"
        request = build_inference_request(
            request_id=req_id,
            case_id=case_id,
            photo_id=photo.photo_id,
            photo_sha256=photo.sha256,
            image_relative_path=photo.original_path,
            image_width=meta.display_width,
            image_height=meta.display_height,
            vocabulary=vocab,
            postprocess_config=pp_cfg,
            include_contextual=include_contextual,
        )

        written_path: Path | None = None
        if output_dir is not None:
            written_path = write_request_package(request, Path(output_dir))
        return request, written_path

    def import_sam3_response(
        self,
        case_id: str,
        package_dir: Path | str,
        *,
        generate_preview: bool = True,
        show_masks: bool = True,
    ) -> DetectionRunResult:
        """Validate and idempotently import a SAM 3 response package into Module 2 storage."""
        pkg_path = Path(package_dir)
        response = validate_response_package(pkg_path, verify_masks=True)

        if response.case_id != case_id:
            raise IntegrityError(
                f"Response case_id '{response.case_id}' does not match target case '{case_id}'."
            )

        photo = self.store.get_photo(case_id, response.photo_id)
        if not self.store.verify_photo_integrity(case_id, photo.photo_id):
            raise IntegrityError(
                f"Integrity verification failed for photo '{photo.photo_id}' in case '{case_id}'; import aborted."
            )
        if response.photo_sha256.lower() != photo.sha256.lower():
            raise IntegrityError(
                f"Response photo_sha256 mismatch for '{photo.photo_id}': "
                f"expected {photo.sha256}, got {response.photo_sha256}"
            )

        if response.status != "completed":
            raise DetectorError(
                f"Cannot import SAM 3 response '{response.request_id}' with status='{response.status}': "
                f"{'; '.join(response.errors) or 'non-completed status'}"
            )

        existing_run = self.store.find_run_by_request_id(case_id, photo.photo_id, response.request_id)
        if existing_run is not None:
            existing_cands = self.store.list_candidates(
                case_id, photo_id=photo.photo_id, run_id=existing_run.run_id
            )
            return DetectionRunResult(
                run=existing_run,
                photo=photo,
                candidates=existing_cands,
                preview=None,
                warnings=["duplicate_import_skipped"],
            )

        case_dir = self.store._get_case_dir(case_id)
        original_abs_path = case_dir / photo.original_path
        meta = prepare_image_metadata(original_abs_path)
        run_id = self.store.allocate_run_id(case_id)

        mask_by_raw_id = {m.raw_id: m for m in response.masks}
        mask_sources: dict[str, tuple[Path, str, int]] = {}
        for m in response.masks:
            mask_sources[m.raw_id] = (pkg_path / m.relative_path, m.sha256, m.area_pixels)

        rel_inf_dir, stored_masks = self.store.save_sam3_inference_artifacts(
            case_id=case_id,
            run_id=run_id,
            configuration=response.provenance.to_dict(),
            raw_predictions=response.raw_predictions,
            processed_predictions={
                "retained": response.processed_retained,
                "suppressed": response.processed_suppressed,
            },
            mask_sources=mask_sources,
        )

        warnings: list[str] = []
        new_candidates: list[DetectionCandidate] = []
        masks_by_ref: dict[str, Any] = {}

        for idx, item in enumerate(response.processed_retained):
            raw_id = str(item["raw_id"])
            canonical = str(item["canonical_label"])
            display = str(item["display_label"])
            bbox_raw = tuple(float(v) for v in item["bbox_xyxy"])
            try:
                clipped_bbox = validate_and_clip_bbox(
                    bbox_raw,  # type: ignore[arg-type]
                    meta.display_width,
                    meta.display_height,
                )
            except (ValueError, DetectorError) as err:
                warnings.append(f"Skipped out-of-bounds SAM 3 prediction '{canonical}' ({raw_id}): {err}")
                continue

            det_id, det_ref = self.store.allocate_detection_ref(case_id, photo.photo_id)
            norm_bbox = normalize_bbox_xyxy(clipped_bbox, meta.display_width, meta.display_height)
            m_meta = stored_masks.get(raw_id, {})

            candidate = DetectionCandidate(
                det_id=det_id,
                ref=det_ref,
                photo_id=photo.photo_id,
                run_id=run_id,
                class_id=idx,
                class_name=canonical,
                confidence=float(item["confidence"]),
                bbox_xyxy=clipped_bbox,
                image_width=meta.display_width,
                image_height=meta.display_height,
                normalized_bbox_xyxy=norm_bbox,
                disposition="unreviewed",
                dismissal_reason=None,
                canonical_label=canonical,
                display_label=display,
                source_prompt=str(item.get("source_prompt", canonical)),
                mask_ref=m_meta.get("mask_ref"),
                mask_sha256=m_meta.get("mask_sha256"),
                mask_area_pixels=m_meta.get("mask_area_pixels"),
                mask_format=m_meta.get("mask_format"),
                processing_status="retained",
                suppression_reason=None,
            )
            new_candidates.append(candidate)

        self.store.save_candidates(case_id, new_candidates)

        if show_masks:
            for c in new_candidates:
                if c.mask_ref is not None:
                    loaded_m = self.store.load_candidate_mask(case_id, c.ref, verify_sha256=True)
                    if loaded_m is not None:
                        masks_by_ref[c.ref] = loaded_m

        preview_result: PreviewResult | None = None
        rel_preview_path: str | None = None
        if generate_preview:
            rel_preview_path = self._build_preview_rel_path(photo, run_id, len(new_candidates))
            preview_abs_path = case_dir / rel_preview_path
            preview_result = render_annotated_preview(
                original_abs_path,
                preview_abs_path,
                new_candidates,
                exif_orientation=photo.exif_orientation,
                _pil_loader=self._pil_loader,
                masks_by_ref=masks_by_ref or None,
                show_masks=show_masks,
            )

        completed_run = DetectionRun(
            run_id=run_id,
            photo_id=photo.photo_id,
            case_id=case_id,
            model_name=response.provenance.model_id,
            model_version=response.provenance.transformers_version,
            weights_identifier=response.provenance.checkpoint_revision,
            confidence_threshold=0.25,
            iou_threshold=0.50,
            image_size=max(meta.display_width, meta.display_height),
            device=response.provenance.device,
            executed_at=response.completed_at or datetime.now(timezone.utc).isoformat(),
            status="completed",
            truncated=False,
            truncation_warning=None,
            preview_path=rel_preview_path,
            backend_type="sam3",
            request_id=response.request_id,
            checkpoint_revision=response.provenance.checkpoint_revision,
            vocabulary_version=response.provenance.vocabulary_version,
            vocabulary_sha256=response.provenance.vocabulary_sha256,
            postprocess_version=response.provenance.postprocess_version,
            postprocess_sha256=response.provenance.postprocess_sha256,
            suppressed_count=len(response.processed_suppressed),
            inference_dir=rel_inf_dir,
        )
        self.store.save_detection_run(case_id, completed_run)

        return DetectionRunResult(
            run=completed_run,
            photo=photo,
            candidates=new_candidates,
            preview=preview_result,
            warnings=warnings,
        )

    def run_sam3_worker(
        self,
        case_id: str,
        photo_id: str,
        worker: SAM3WorkerBackend,
        *,
        vocabulary: ForensicVocabulary | None = None,
        postprocess_config: PostProcessConfig | None = None,
        custom_prompts: list[str] | None = None,
        include_contextual: bool = False,
        exclusion_regions: list[ExclusionRegion] | None = None,
        generate_preview: bool = True,
        show_masks: bool = True,
    ) -> DetectionRunResult:
        """Execute end-to-end SAM 3 inference via a SAM3WorkerBackend and import results."""
        photo = self.store.get_photo(case_id, photo_id)
        case_dir = self.store._get_case_dir(case_id)
        original_abs_path = case_dir / photo.original_path

        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = Path(tmpdir)
            req, _ = self.create_sam3_request(
                case_id,
                photo.photo_id,
                vocabulary=vocabulary,
                postprocess_config=postprocess_config,
                custom_prompts=custom_prompts,
                include_contextual=include_contextual,
                exclusion_regions=exclusion_regions,
                output_dir=pkg_dir,
            )
            worker.execute_request(req, original_abs_path, pkg_dir)
            return self.import_sam3_response(
                case_id,
                pkg_dir,
                generate_preview=generate_preview,
                show_masks=show_masks,
            )

    def run_roboflow_sam3(
        self,
        case_id: str,
        photo_id: str,
        *,
        worker: RoboflowSAM3Worker | None = None,
        config: RoboflowConfig | None = None,
        vocabulary: ForensicVocabulary | None = None,
        postprocess_config: PostProcessConfig | None = None,
        custom_prompts: list[str] | None = None,
        include_contextual: bool = False,
        exclusion_regions: list[ExclusionRegion] | None = None,
        generate_preview: bool = True,
        show_masks: bool = True,
    ) -> DetectionRunResult:
        """Primary SAM 3 detection path using Roboflow Serverless SAM 3."""
        vocab = vocabulary or load_vocabulary()
        if custom_prompts:
            vocab = vocab.with_custom_concepts(custom_prompts)
        active_worker = worker or RoboflowSAM3Worker(vocab, config=config)
        return self.run_sam3_worker(
            case_id,
            photo_id,
            active_worker,
            vocabulary=vocab,
            postprocess_config=postprocess_config,
            custom_prompts=None,
            include_contextual=include_contextual,
            exclusion_regions=exclusion_regions,
            generate_preview=generate_preview,
            show_masks=show_masks,
        )

    # --------------------------------------------------------------------------
    # Stage Y6: Case-Context Export
    # --------------------------------------------------------------------------

    def export_case_context(self, case_id: str, **kwargs: Any) -> ExportResult:
        """Exports Module 2 case state into a schema-validated Module 1 case_context."""
        return _export_case_context(self.store, case_id, **kwargs)
