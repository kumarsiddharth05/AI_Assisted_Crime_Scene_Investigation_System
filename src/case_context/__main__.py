"""Deterministic menu-driven Investigator Workflow CLI (Phase C7)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.case_context.exceptions import CaseContextError
from src.case_context.models import CONTEXT_CATEGORIES, NOTE_TYPES, TEMPORAL_PRECISIONS
from src.case_context.service import CaseContextService
from src.persistence.exceptions import PersistenceError
from src.persistence.workspace import InvestigationWorkspace
from src.timeline.exceptions import TimelineError
from src.timeline.formatter import format_timeline_text
from src.timeline.service import TimelineService

_TIER_B_CATEGORIES: tuple[str, ...] = (
    "spatial_inconsistency",
    "timeline_contradiction",
    "contextual_contradiction",
)


@dataclass(frozen=True)
class CLIActionResult:
    """Structured outcome returned by each CLI action handler."""

    ok: bool
    action: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InvestigationCLI:
    """Deterministic menu-driven CLI integrating persistence, context, timeline, visual, and analysis."""

    def __init__(
        self,
        workspace: InvestigationWorkspace,
        *,
        actor: str = "investigator",
        active_case_id: str | None = None,
        extraction_backend: Any = None,
        analysis_client: Any = None,
        analysis_config: Any = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.workspace = workspace
        self.actor = actor
        self.active_case_id = active_case_id
        self.extraction_backend = extraction_backend
        self.analysis_client = analysis_client
        self.analysis_config = analysis_config
        self.input_fn = input_fn
        self.output_fn = output_fn

        self.context_service = CaseContextService(workspace)
        self.timeline_service = TimelineService(workspace)
        self._visual_bridge: Any = None
        self._prompt_builder: Any = None
        self._analysis_service: Any = None
        self._extraction_service: Any = None
        self.history: list[CLIActionResult] = []

    def _get_visual_bridge(self) -> Any:
        if self._visual_bridge is None:
            from src.case_context.yolo_bridge import VisualPersistenceBridge

            self._visual_bridge = VisualPersistenceBridge(self.workspace, self.context_service)
        return self._visual_bridge

    def _get_prompt_builder(self) -> Any:
        if self._prompt_builder is None:
            from src.case_context.prompt_builder import CaseContextPromptBuilder

            self._prompt_builder = CaseContextPromptBuilder(self.workspace)
        return self._prompt_builder

    def _get_analysis_service(self) -> Any:
        if self._analysis_service is None:
            from src.case_context.analysis_service import CaseAnalysisService

            self._analysis_service = CaseAnalysisService(
                self.workspace, prompt_builder=self._get_prompt_builder()
            )
        return self._analysis_service

    def _get_extraction_service(self) -> Any:
        if self.extraction_backend is None:
            return None
        if self._extraction_service is None:
            from src.case_context.extraction_service import ContextExtractionService

            self._extraction_service = ContextExtractionService(
                self.workspace, self.context_service, self.extraction_backend
            )
        return self._extraction_service

    def available_actions(self) -> list[tuple[str, str]]:
        """Return deterministic menu options based on whether a case is currently open."""
        actions: list[tuple[str, str]] = [
            ("1", "Create Investigation"),
            ("2", "Open / Select Investigation"),
            ("3", "List Investigations"),
        ]
        if self.active_case_id is not None:
            actions.extend([
                ("4", "Record / Edit Investigator Note"),
                ("5", "Manage Manual Context Records"),
                ("6", "Extract Structured Context from Note"),
                ("7", "Review Extracted Candidates"),
                ("8", "Visual Evidence & Context Association"),
                ("9", "Generate & View Deterministic Timeline"),
                ("10", "Run Analytical Engine"),
                ("11", "Review Investigation Results"),
                ("12", "Verify Workspace Integrity"),
            ])
        actions.append(("0", "Exit"))
        return actions

    def _prompt(self, label: str) -> str:
        return self.input_fn(label).strip()

    def _record(self, res: CLIActionResult) -> CLIActionResult:
        self.history.append(res)
        return res

    def run(self) -> int:
        """Execute deterministic menu loop until Exit (0) or EOF/KeyboardInterrupt."""
        while True:
            self.output_fn("\n" + "=" * 60)
            self.output_fn("=== Crime Scene Investigation Integrated Workspace CLI ===")
            self.output_fn("=" * 60)
            self.output_fn(f"Active Case: {self.active_case_id or 'None'}")
            actions = self.available_actions()
            valid_codes = {code for code, _ in actions}
            for code, label in actions:
                self.output_fn(f"  {code}. {label}")

            try:
                choice = self._prompt("Select option: ")
            except (EOFError, KeyboardInterrupt):
                self.output_fn("\nExiting Investigation CLI.")
                self._record(CLIActionResult(True, "exit", "Session terminated."))
                return 0

            if choice == "0":
                self.output_fn("Exiting Investigation CLI.")
                self._record(CLIActionResult(True, "exit", "Exited cleanly."))
                return 0

            if choice not in valid_codes:
                msg = f"Invalid or unavailable menu choice: '{choice}'."
                self.output_fn(f"[ERROR] {msg}")
                self._record(CLIActionResult(False, "invalid_choice", msg))
                continue

            try:
                res = self._dispatch(choice)
                self._record(res)
            except (CaseContextError, PersistenceError, TimelineError, ValueError) as exc:
                msg = str(exc)
                self.output_fn(f"[ERROR] {msg}")
                self._record(CLIActionResult(False, f"action_{choice}", msg))
            except (EOFError, KeyboardInterrupt):
                self.output_fn("\nInput closed. Exiting Investigation CLI.")
                self._record(CLIActionResult(True, "exit", "EOF received."))
                return 0

    def _dispatch(self, choice: str) -> CLIActionResult:
        handlers: dict[str, Callable[[], CLIActionResult]] = {
            "1": self._action_create_case,
            "2": self._action_open_case,
            "3": self._action_list_cases,
            "4": self._action_notes,
            "5": self._action_manual_context,
            "6": self._action_extract_note,
            "7": self._action_review_candidates,
            "8": self._action_visual_evidence,
            "9": self._action_timeline,
            "10": self._action_run_analysis,
            "11": self._action_review_results,
            "12": self._action_verify_integrity,
        }
        return handlers[choice]()

    # ------------------------------------------------------------------
    # Action Handlers (1-12)
    # ------------------------------------------------------------------

    def _action_create_case(self) -> CLIActionResult:
        case_id = self._prompt("Case ID: ")
        title = self._prompt("Title: ")
        description = self._prompt("Background / Description (optional): ") or None
        location = self._prompt("Location (optional): ") or None
        rooms_raw = self._prompt("Rooms covered (comma-separated, optional): ")
        rooms = [r.strip() for r in rooms_raw.split(",") if r.strip()] if rooms_raw else None
        rec = self.context_service.create_case(
            case_id,
            title,
            description=description,
            location=location,
            investigator=self.actor,
            rooms_covered=rooms,
        )
        self.active_case_id = rec.case_id
        msg = f"Created and opened case '{rec.case_id}' ({rec.title})."
        self.output_fn(msg)
        return CLIActionResult(True, "create_case", msg, {"case": rec.to_dict()})

    def _action_open_case(self) -> CLIActionResult:
        case_id = self._prompt("Enter Case ID to open: ")
        rec = self.context_service.open_case(case_id)
        self.active_case_id = rec.case_id
        msg = f"Opened case '{rec.case_id}' ({rec.title}, status={rec.status})."
        self.output_fn(msg)
        return CLIActionResult(True, "open_case", msg, {"case": rec.to_dict()})

    def _action_list_cases(self) -> CLIActionResult:
        cases = self.context_service.list_cases(include_archived=True)
        if not cases:
            self.output_fn("No investigations recorded in workspace.")
        else:
            for c in cases:
                self.output_fn(f"  - {c.case_id}: {c.title} [{c.status}]")
        return CLIActionResult(True, "list_cases", f"Listed {len(cases)} case(s).", {"count": len(cases)})

    def _action_notes(self) -> CLIActionResult:
        assert self.active_case_id is not None
        sub = self._prompt("Note action [a=add, e=edit, v=view revisions]: ").lower()
        if sub == "a":
            note_type = self._prompt(f"Note type {NOTE_TYPES} [default: observation]: ") or "observation"
            content = self.input_fn("Note text: ")
            note = self.context_service.add_note(
                self.active_case_id, content, note_type=note_type, author=self.actor
            )
            msg = f"Recorded {note.ref} (rev {note.current_revision})."
            self.output_fn(msg)
            return CLIActionResult(True, "add_note", msg, {"note": note.to_dict()})
        if sub == "e":
            note_ref = self._prompt("Note ref (e.g. notes.N1): ")
            new_content = self.input_fn("New note text: ")
            reason = self._prompt("Change reason (optional): ") or None
            note = self.context_service.edit_note(
                self.active_case_id, note_ref, new_content, author=self.actor, change_reason=reason
            )
            msg = f"Updated {note.ref} to revision {note.current_revision}."
            self.output_fn(msg)
            return CLIActionResult(True, "edit_note", msg, {"note": note.to_dict()})
        if sub == "v":
            note_ref = self._prompt("Note ref (e.g. notes.N1): ")
            revs = self.context_service.list_note_revisions(self.active_case_id, note_ref)
            for rev in revs:
                self.output_fn(f"  rev {rev.revision_number} ({rev.created_at}): {rev.content}")
            return CLIActionResult(True, "view_revisions", f"Listed {len(revs)} revision(s).")
        raise ValueError(f"Unknown note sub-action '{sub}'.")

    def _action_manual_context(self) -> CLIActionResult:
        assert self.active_case_id is not None
        sub = self._prompt("Context action [c=create, l=list]: ").lower()
        if sub == "c":
            self.output_fn(f"Categories: {', '.join(CONTEXT_CATEGORIES)}")
            cat = self._prompt("Category: ")
            content = self._prompt("Content: ")
            attr = self._prompt("Attribution (optional): ") or None
            src_note = self._prompt("Source note ref (optional, e.g. notes.N1): ") or None
            texp = self._prompt("Temporal expression (optional): ") or None
            tprec = None
            if texp:
                tprec = self._prompt(f"Temporal precision {TEMPORAL_PRECISIONS} [optional]: ") or None
            rec = self.context_service.create_context_record(
                self.active_case_id,
                cat,
                content,
                attribution=attr,
                source_note_ref=src_note,
                temporal_expression=texp,
                temporal_precision=tprec,
                created_by=self.actor,
            )
            msg = f"Created manual context record {rec.ref} ({rec.category})."
            self.output_fn(msg)
            return CLIActionResult(True, "create_context", msg, {"record": rec.to_dict()})
        if sub == "l":
            recs = self.context_service.list_context_records(self.active_case_id, status="active")
            for r in recs:
                self.output_fn(f"  - {r.ref} [{r.category}, {r.origin}]: {r.content}")
            return CLIActionResult(True, "list_context", f"Listed {len(recs)} active record(s).")
        raise ValueError(f"Unknown context sub-action '{sub}'.")

    def _action_extract_note(self) -> CLIActionResult:
        assert self.active_case_id is not None
        ext_svc = self._get_extraction_service()
        if ext_svc is None:
            msg = (
                "No extraction backend is configured (offline manual mode). "
                "Use option 5 to create manual context records, or launch with --extraction-stub / --groq. "
                "Original notes remain untouched."
            )
            self.output_fn(f"[INFO] {msg}")
            return CLIActionResult(False, "extract_note", msg)

        note_ref = self._prompt("Note ref to extract (e.g. notes.N1): ")
        res = ext_svc.extract_note(self.active_case_id, note_ref, actor=self.actor)
        msg = (
            f"Extraction run {res.run.extraction_run_id} status={res.run.status}, "
            f"candidates={len(res.candidates)}, reused={res.reused_existing}."
        )
        self.output_fn(msg)
        return CLIActionResult(True, "extract_note", msg, res.to_dict())

    def _action_review_candidates(self) -> CLIActionResult:
        assert self.active_case_id is not None
        ext_svc = self._get_extraction_service()
        if ext_svc is None:
            from src.case_context.extraction_service import ContextExtractionService
            from src.case_context.extractor import StubExtractionBackend

            ext_svc = ContextExtractionService(
                self.workspace, self.context_service, StubExtractionBackend()
            )
        pending = ext_svc.list_candidates(self.active_case_id, review_status="pending")
        if not pending:
            msg = "No pending extraction candidates to review."
            self.output_fn(msg)
            return CLIActionResult(True, "review_candidates", msg, {"reviewed": 0})

        reviewed = 0
        for cand in pending:
            note_rev = self.context_service.get_note_revision(
                self.active_case_id, cand.source_note_ref, cand.source_revision
            )
            self.output_fn("\n--- Pending Extraction Candidate ---")
            self.output_fn(f"Candidate ID: {cand.candidate_id}")
            self.output_fn(f"Originating Note ({cand.source_note_ref} rev {cand.source_revision}): {note_rev.content}")
            self.output_fn(f"Category: {cand.category} | Attribution: {cand.attribution}")
            self.output_fn(f"Content: {cand.content}")
            self.output_fn(f"Excerpt: {cand.source_excerpt}")
            if cand.temporal_information is not None:
                self.output_fn(
                    f"Temporal: {cand.temporal_information.original_expression!r} "
                    f"(norm={cand.temporal_information.normalized_time}, prec={cand.temporal_information.precision})"
                )
            self.output_fn(f"Evidence Refs: {list(cand.evidence_refs)}")

            decision = self._prompt("Decision [accept / correct / reject / skip]: ").lower()
            if decision == "skip":
                continue
            if decision == "accept":
                rec = ext_svc.accept_candidate(self.active_case_id, cand.candidate_id, actor=self.actor)
                self.output_fn(f"Accepted as {rec.ref}.")
                reviewed += 1
            elif decision == "correct":
                new_cat = self._prompt(f"Corrected category [Enter to keep '{cand.category}']: ") or None
                new_content = self._prompt("Corrected content [Enter to keep]: ") or None
                reason = self._prompt("Correction reason (optional): ") or None
                rec = ext_svc.correct_candidate(
                    self.active_case_id,
                    cand.candidate_id,
                    actor=self.actor,
                    category=new_cat,
                    content=new_content,
                    reason=reason,
                )
                self.output_fn(f"Corrected and committed as {rec.ref}.")
                reviewed += 1
            elif decision == "reject":
                reason = self._prompt("Rejection reason (optional): ") or None
                ext_svc.reject_candidate(
                    self.active_case_id, cand.candidate_id, actor=self.actor, reason=reason
                )
                self.output_fn(f"Rejected candidate {cand.candidate_id}.")
                reviewed += 1
            else:
                raise ValueError(f"Invalid review decision '{decision}'.")

        return CLIActionResult(True, "review_candidates", f"Reviewed {reviewed} candidate(s).", {"reviewed": reviewed})

    def _action_visual_evidence(self) -> CLIActionResult:
        assert self.active_case_id is not None
        bridge = self._get_visual_bridge()
        sub = self._prompt("Visual action [s=summary, m=manual evidence, l=link context to visual]: ").lower()
        if sub == "s":
            summary = bridge.get_visual_summary(self.active_case_id)
            self.output_fn(
                f"Photos: {summary['photos_count']}, Detections: {summary['detections_total']} "
                f"(unreviewed={len(summary['detections_by_disposition']['unreviewed'])}, "
                f"confirmed={len(summary['detections_by_disposition']['confirmed'])}), "
                f"Confirmed Evidence: {summary['evidence_count']} {summary['evidence_refs']}"
            )
            return CLIActionResult(True, "visual_summary", "Displayed visual summary.", summary)
        if sub == "m":
            from src.yolo.detector import StubDetectorBackend

            label = self._prompt("Evidence label: ")
            desc = self._prompt("Description (optional): ")
            yolo_svc = bridge.create_detection_service(StubDetectorBackend())
            ev, _ = yolo_svc.create_manual_evidence(
                self.active_case_id, label=label, description=desc, created_by=self.actor
            )
            msg = f"Created confirmed manual evidence {ev.ref} ({ev.label})."
            self.output_fn(msg)
            return CLIActionResult(True, "create_manual_evidence", msg, {"evidence": ev.to_dict()})
        if sub == "l":
            ctx_ref = self._prompt("Context record ref (e.g. context.C1): ")
            target_type = self._prompt("Target type [photo / detection / evidence]: ").lower()
            target_ref = self._prompt("Target ref (e.g. evidence.E1): ")
            assoc = bridge.associate_context_with_visual(
                self.active_case_id, ctx_ref, target_type, target_ref, actor=self.actor
            )
            if assoc.forensic_notice:
                self.output_fn(f"[NOTICE] {assoc.forensic_notice}")
            msg = f"Linked {ctx_ref} -> {target_ref}."
            self.output_fn(msg)
            return CLIActionResult(True, "associate_visual", msg, assoc.to_dict())
        raise ValueError(f"Unknown visual sub-action '{sub}'.")

    def _action_timeline(self) -> CLIActionResult:
        assert self.active_case_id is not None
        view = self.timeline_service.regenerate_timeline(self.active_case_id)
        formatted = format_timeline_text(view)
        self.output_fn(formatted)
        return CLIActionResult(
            True,
            "regenerate_timeline",
            f"Timeline generated ({len(view.ordered_events)} ordered, {len(view.unresolved_events)} unresolved).",
            view.to_dict(),
        )

    def _action_run_analysis(self) -> CLIActionResult:
        assert self.active_case_id is not None
        anl_svc = self._get_analysis_service()
        mode = self._prompt("Analysis mode [tier_a / timeline_contradiction / spatial_inconsistency / contextual_contradiction]: ").lower()
        if mode in ("tier_a", "tier_a_only"):
            run = anl_svc.run_analysis(self.active_case_id, tier_a_only=True, actor=self.actor)
        elif mode in _TIER_B_CATEGORIES:
            run = anl_svc.run_analysis(
                self.active_case_id,
                tier_b_types=[mode],
                client=self.analysis_client,
                config=self.analysis_config,
                actor=self.actor,
            )
        else:
            raise ValueError(f"Unsupported analysis mode '{mode}'.")
        msg = (
            f"Analysis {run.analysis_id} completed: result_state={run.result_state}, "
            f"tier_a_flags={len(run.tier_a_flags)}, findings={len(run.findings)}."
        )
        self.output_fn(msg)
        return CLIActionResult(True, "run_analysis", msg, run.to_dict())

    def _action_review_results(self) -> CLIActionResult:
        assert self.active_case_id is not None
        overview = self.context_service.get_case_overview(self.active_case_id)
        tl_view = self.timeline_service.get_timeline(self.active_case_id)
        runs = self._get_analysis_service().list_analysis_runs(self.active_case_id)

        self.output_fn(f"\n=== Investigation Summary: {overview.case_id} ({overview.title}) ===")
        self.output_fn(
            f"Notes: {overview.notes_count} | Active Context: {overview.active_context_count} | "
            f"Evidence: {overview.evidence_count} | Timeline Active: {len(tl_view.ordered_events) + len(tl_view.unresolved_events)}"
        )
        for r in runs:
            state_lbl = "CURRENT" if r.is_current_state else "HISTORICAL"
            self.output_fn(
                f"  - [{r.analysis_id}] {r.requested_category} -> {r.result_state} "
                f"({state_lbl}, tier_a={len(r.tier_a_flags)}, findings={len(r.findings)})"
            )
            for f in r.findings:
                self.output_fn(f"      * {f.suggestion_id} [{f.severity}] {f.description}")
        return CLIActionResult(
            True,
            "review_results",
            f"Displayed summary with {len(runs)} persisted analysis run(s).",
            {"overview": overview.to_dict(), "runs_count": len(runs)},
        )

    def _action_verify_integrity(self) -> CLIActionResult:
        report = self.workspace.verify_workspace_integrity()
        msg = (
            f"Workspace integrity ok={report['ok']}, "
            f"checked_assets={report['checked_assets']}, "
            f"asset_failures={len(report['asset_failures'])}."
        )
        self.output_fn(msg)
        return CLIActionResult(bool(report["ok"]), "verify_integrity", msg, report)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.case_context",
        description="Integrated Crime Scene Investigation Workspace CLI (Phases C1-C7)",
    )
    parser.add_argument("--workspace-dir", default="workspace", help="Workspace root directory (default: workspace)")
    parser.add_argument("--case-id", default=None, help="Optional case ID to open on startup")
    parser.add_argument("--actor", default="investigator", help="Investigator actor ID (default: investigator)")
    parser.add_argument("--extraction-stub", action="store_true", help="Enable offline StubExtractionBackend")
    parser.add_argument("--tier-a-only", action="store_true", help="Default safe offline Tier A analysis mode")
    parser.add_argument("--groq", action="store_true", help="Enable GroqExtractionClient & Groq LLMClient")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    extraction_backend: Any = None
    analysis_client: Any = None
    analysis_config: Any = None

    if args.extraction_stub:
        from src.case_context.extractor import StubExtractionBackend

        extraction_backend = StubExtractionBackend()
    elif args.groq:
        from src.case_context.extractor import GroqExtractionClient
        from src.llm import LLMClient, LLMConfig

        extraction_backend = GroqExtractionClient()
        analysis_config = LLMConfig(provider="groq")
        analysis_client = LLMClient(config=analysis_config)

    try:
        with InvestigationWorkspace(Path(args.workspace_dir)) as ws:
            cli = InvestigationCLI(
                ws,
                actor=args.actor,
                active_case_id=args.case_id,
                extraction_backend=extraction_backend,
                analysis_client=analysis_client,
                analysis_config=analysis_config,
            )
            return cli.run()
    finally:
        if analysis_client is not None:
            analysis_client.close()


if __name__ == "__main__":
    raise SystemExit(main())
