"""Offline tests for Phase C2 Investigator Knowledge Management (src/case_context/)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.case_context import (
    CONTEXT_CATEGORIES,
    ArchivedCaseError,
    CaseContextService,
    ReferenceResolutionError,
    RevisionNotFoundError,
    ValidationError,
)
from src.persistence import InvestigationWorkspace

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_c2_case_lifecycle_and_archive_guards(tmp_path: Path) -> None:
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        svc = CaseContextService(ws)

        created = svc.create_case(
            "CASE-01",
            "  Study Break-In  ",
            case_type="burglary",
            location="Belagavi",
            investigator="Det. Rao",
            rooms_covered=["study", " hallway ", "study"],
        )
        assert created.status == "open"
        assert created.title == "Study Break-In"
        assert created.rooms_covered == ("study", "hallway")

        opened = svc.open_case("CASE-01")
        assert opened.case_id == "CASE-01"

        updated = svc.update_case("CASE-01", title="Study Break-In (Updated)", location="Camp, Belagavi")
        assert updated.title == "Study Break-In (Updated)"
        assert updated.location == "Camp, Belagavi"

        # Archive blocks mutations
        archived = svc.archive_case("CASE-01")
        assert archived.status == "archived"
        assert len(svc.list_cases(include_archived=False)) == 0
        assert len(svc.list_cases(include_archived=True)) == 1

        with pytest.raises(ArchivedCaseError):
            svc.update_case("CASE-01", title="Should Fail")
        with pytest.raises(ArchivedCaseError):
            svc.add_note("CASE-01", "Blocked note")
        with pytest.raises(ArchivedCaseError):
            svc.create_context_record("CASE-01", "observation", "Blocked context")

        # Close also blocks mutations, reopen restores editability
        svc.close_case("CASE-01")
        assert svc.open_case("CASE-01").status == "closed"
        with pytest.raises(ArchivedCaseError):
            svc.add_note("CASE-01", "Still blocked")

        reopened = svc.reopen_case("CASE-01")
        assert reopened.status == "open"
        note = svc.add_note("CASE-01", "Reopened and editable.")
        assert note.ref == "notes.N1"

        overview = svc.get_case_overview("CASE-01")
        assert overview.notes_count == 1
        assert overview.status == "open"


def test_c2_notes_exact_preservation_revisions_and_archive(tmp_path: Path) -> None:
    narrative_v1 = (
        "Neighbor stated he heard glass breaking around 21:45 — possibly from the balcony.\n"
        "  Two footprints were observed leading toward the hallway door; lighting was poor."
    )
    narrative_v2 = narrative_v1 + "\nFollow-up: neighbor clarified the sound came from the study window."

    with InvestigationWorkspace(tmp_path / "ws") as ws:
        svc = CaseContextService(ws)
        svc.create_case("CASE-N", "Narrative Case")

        with pytest.raises(ValidationError):
            svc.add_note("CASE-N", "   \n\t ")

        n1 = svc.add_note("CASE-N", narrative_v1, note_type="witness_statement", author="Officer A")
        assert n1.ref == "notes.N1"
        assert n1.current_revision == 1
        assert n1.current_content == narrative_v1

        # Identical no-op edit rejected
        with pytest.raises(ValidationError):
            svc.edit_note("CASE-N", "notes.N1", narrative_v1)

        n1_v2 = svc.edit_note(
            "CASE-N",
            "notes.N1",
            narrative_v2,
            author="Officer B",
            change_reason="Follow-up clarification",
        )
        assert n1_v2.current_revision == 2
        assert n1_v2.current_content == narrative_v2

        revs = svc.list_note_revisions("CASE-N", "notes.N1")
        assert len(revs) == 2
        assert revs[0].content == narrative_v1
        assert revs[1].content == narrative_v2
        assert revs[0].content_sha256 != revs[1].content_sha256

        with pytest.raises(RevisionNotFoundError):
            svc.get_note_revision("CASE-N", "notes.N1", 99)

        # Archiving preserves history and never reuses notes.N1
        archived_n1 = svc.archive_note("CASE-N", "notes.N1")
        assert archived_n1.is_archived is True
        assert len(svc.list_notes("CASE-N", include_archived=False)) == 0
        assert len(svc.list_notes("CASE-N", include_archived=True)) == 1

        n2 = svc.add_note("CASE-N", "Second note after archive.")
        assert n2.ref == "notes.N2"


def test_c2_stale_propagation_on_note_edit_and_context_withdraw(tmp_path: Path) -> None:
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        svc = CaseContextService(ws)
        svc.create_case("CASE-STALE", "Stale Propagation Case")
        note = svc.add_note("CASE-STALE", "Knife observed near kitchen door at 21:15.")
        ctx = svc.create_context_record(
            "CASE-STALE",
            "observation",
            "Knife near kitchen door",
            source_note_ref="notes.N1",
        )

        # Seed a pending extraction candidate and active timeline events linked to note/context
        with ws.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO extraction_runs (
                    extraction_run_id, case_id, note_id, provider, model, status, created_at
                ) VALUES ('ER1', 'CASE-STALE', ?, 'groq', 'test', 'completed', '2026-12-12T00:00:00Z')
                """,
                (note.note_id,),
            )
            conn.execute(
                """
                INSERT INTO extraction_candidates (
                    candidate_id, case_id, extraction_run_id, category, title, summary, source_ref, review_status, created_at
                ) VALUES ('EC1', 'CASE-STALE', 'ER1', 'observation', 'Knife', 'Knife near door', 'notes.N1', 'pending', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO timeline_events (
                    event_id, case_id, ref, event_time, description, status, created_at, updated_at
                ) VALUES ('TL1', 'CASE-STALE', 'timeline.T1', '21:15', 'Knife observed', 'active', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO timeline_sources (
                    source_id, case_id, event_id, source_label, source_ref, created_at
                ) VALUES ('TS1', 'CASE-STALE', 'TL1', 'note', 'notes.N1', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO timeline_events (
                    event_id, case_id, ref, event_time, description, status, created_at, updated_at
                ) VALUES ('TL2', 'CASE-STALE', 'timeline.T2', '21:20', 'Context-backed event', 'active', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO timeline_sources (
                    source_id, case_id, event_id, source_label, source_ref, created_at
                ) VALUES ('TS2', 'CASE-STALE', 'TL2', 'context', ?, '2026-12-12T00:00:00Z')
                """,
                (ctx.ref,),
            )

        svc.edit_note("CASE-STALE", "notes.N1", "Knife observed near hallway door at 21:15.")
        svc.withdraw_context_record("CASE-STALE", ctx.ref)

        stale = svc.list_stale_items("CASE-STALE")
        stale_targets = {(s["target_table"], s["target_id"]) for s in stale}
        assert ("extraction_candidates", "EC1") in stale_targets
        assert ("timeline_events", "TL1") in stale_targets
        assert ("timeline_events", "TL2") in stale_targets


def test_c2_all_eight_categories_grounding_and_reference_isolation(tmp_path: Path) -> None:
    with InvestigationWorkspace(tmp_path / "ws") as ws:
        svc = CaseContextService(ws)
        svc.create_case("CASE-A", "Case A")
        svc.create_case("CASE-B", "Case B")

        svc.add_note("CASE-A", "Witness saw a red sedan around 21:40 near the gate.")
        svc.add_note("CASE-B", "Other case note.")

        # Seed same-case photo, detection, and evidence in CASE-A
        with ws.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256, width, height, created_at
                ) VALUES ('P1', 'CASE-A', 'photos.P1', 'photos/originals/p1.png', 'a' * 1, 100, 100, '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO detection_runs (
                    run_id, case_id, photo_id, backend_type, model_name, status, created_at
                ) VALUES ('RUN1', 'CASE-A', 'P1', 'stub', 'stub', 'completed', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO detections (
                    detection_id, case_id, run_id, photo_id, ref, class_name, confidence, bbox_json, created_at, updated_at
                ) VALUES ('D1', 'CASE-A', 'RUN1', 'P1', 'photos.P1.d1', 'knife', 0.91, '[0,0,10,10]', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')
                """
            )
            conn.execute(
                """
                INSERT INTO evidence (
                    evidence_id, case_id, ref, label, creation_source, created_at, updated_at
                ) VALUES ('E1', 'CASE-A', 'evidence.E1', 'Kitchen Knife', 'manual', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')
                """
            )

        # Create manual records across all 8 categories
        created_refs: list[str] = []
        for idx, cat in enumerate(CONTEXT_CATEGORIES, start=1):
            rec = svc.create_context_record(
                "CASE-A",
                cat,
                f"Manual entry {idx} for {cat}",
                attribution="Witness W1" if cat in ("witness_statement", "hypothesis", "uncertainty", "temporal_information") else None,
                source_note_ref="notes.N1",
                source_excerpt="red sedan around 21:40",
                temporal_expression="around 21:40" if cat == "temporal_information" else None,
                temporal_precision="approximate" if cat == "temporal_information" else None,
            )
            assert rec.origin == "manual"
            assert rec.status == "active"
            created_refs.append(rec.ref)

        assert len(svc.list_context_records("CASE-A")) == 8

        # Ungrounded excerpt rejected
        with pytest.raises(ValidationError):
            svc.create_context_record(
                "CASE-A",
                "observation",
                "Fabricated excerpt",
                source_note_ref="notes.N1",
                source_excerpt="blue helicopter",
            )

        # Same-case linking succeeds across note, photo, detection, evidence, context
        target_ref = created_refs[0]
        svc.link_reference("CASE-A", target_ref, "note", "notes.N1")
        svc.link_reference("CASE-A", target_ref, "photo", "photos.P1")
        svc.link_reference("CASE-A", target_ref, "detection", "photos.P1.d1")
        svc.link_reference("CASE-A", target_ref, "evidence", "evidence.E1")
        svc.link_reference("CASE-A", target_ref, "context", created_refs[1])
        assert len(svc.list_references("CASE-A", target_ref)) == 5

        # Self-link, nonexistent, and cross-case ref rejected
        with pytest.raises(ReferenceResolutionError):
            svc.link_reference("CASE-A", target_ref, "context", target_ref)
        with pytest.raises(ReferenceResolutionError):
            svc.link_reference("CASE-A", target_ref, "evidence", "evidence.E999")
        with pytest.raises(ReferenceResolutionError):
            svc.link_reference("CASE-A", target_ref, "note", "notes.N1_MISSING")

        # Cross-case ref: CASE-B cannot link to CASE-A's evidence.E1
        rec_b = svc.create_context_record("CASE-B", "observation", "Case B obs")
        with pytest.raises(ReferenceResolutionError):
            svc.link_reference("CASE-B", rec_b.ref, "evidence", "evidence.E1")


def test_c2_restart_durability_and_zero_llm_imports(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        svc = CaseContextService(ws)
        svc.create_case("CASE-DUR", "Durable Case")
        svc.add_note("CASE-DUR", "Initial note text.")
        svc.edit_note("CASE-DUR", "notes.N1", "Revised note text.")
        rec = svc.create_context_record(
            "CASE-DUR",
            "finding",
            "Durable finding",
            source_note_ref="notes.N1",
            references=[("note", "notes.N1")],
        )
        assert rec.ref == "context.C1"

    with InvestigationWorkspace(ws_root) as ws2:
        svc2 = CaseContextService(ws2)
        assert svc2.open_case("CASE-DUR").title == "Durable Case"
        assert svc2.get_note("CASE-DUR", "notes.N1").current_revision == 2
        assert len(svc2.list_note_revisions("CASE-DUR", "notes.N1")) == 2
        loaded_rec = svc2.get_context_record("CASE-DUR", "context.C1")
        assert loaded_rec.content == "Durable finding"
        assert len(loaded_rec.references) == 1
        assert svc2.add_note("CASE-DUR", "Next monotonic note").ref == "notes.N2"

    # Verify zero src.llm or httpx imports when importing/using src.case_context
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, src.case_context; assert 'src.llm' not in sys.modules and 'httpx' not in sys.modules; print('ISOLATED_OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISOLATED_OK" in proc.stdout
