"""Offline tests for Phase C1 shared persistence layer (C8.1 scenarios)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.persistence import (
    CORE_MIGRATIONS,
    AssetIntegrityError,
    BackupError,
    DuplicateIdentifierError,
    IntegrityViolationError,
    InvestigationWorkspace,
    Migration,
    MigrationError,
    PathSecurityError,
    RecordNotFoundError,
    compute_sha256_bytes,
)

EXPECTED_V1_TABLES = {
    "schema_migrations",
    "cases",
    "case_counters",
    "notes",
    "note_revisions",
    "context_records",
    "context_references",
    "extraction_runs",
    "extraction_candidates",
    "photos",
    "detection_runs",
    "detections",
    "detection_reviews",
    "evidence",
    "timeline_events",
    "timeline_sources",
    "analysis_runs",
    "analysis_findings",
}


def test_c1_auto_initialization_and_v1_schema(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        assert ws.db.schema_version() == len(CORE_MIGRATIONS)
        integrity = ws.db.verify_integrity()
        assert integrity["ok"] is True

        conn = ws.db.connect()
        try:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            fk_on = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            ws.db._release_connection(conn)

    assert fk_on == 1
    assert str(journal_mode).lower() == "wal"
    assert EXPECTED_V1_TABLES.issubset(tables)
    # Spatial tables added via Migration 3; report tables added via Migration 4
    assert {"reports", "report_revisions"}.issubset(tables)

    # Migration 1 (001_initial_schema) alone still contains zero spatial/homography/report tables
    from src.persistence.database import DatabaseManager
    v1_mgr = DatabaseManager(tmp_path / "v1_only.db", auto_migrate=False)
    v1_mgr.migrate(CORE_MIGRATIONS[:1])
    v1_conn = v1_mgr.connect()
    try:
        v1_tables = {
            row["name"]
            for row in v1_conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
    finally:
        v1_mgr._release_connection(v1_conn)
        v1_mgr.close()
    assert not any("spatial" in t or "homography" in t or "report" in t for t in v1_tables)


def test_c1_restart_durability_and_monotonic_counters(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    photo_bytes = b"\x89PNG\r\n\x1a\nfakepngdata"

    with InvestigationWorkspace(ws_root) as ws:
        created = ws.create_case("C-001", "Apartment Burglary", rooms_covered=["living_room"])
        assert created["case_id"] == "C-001"
        assert ws.allocate_ref("C-001", "notes", "notes.N") == "notes.N1"
        assert ws.allocate_ref("C-001", "notes", "notes.N") == "notes.N2"

        def _insert_photo(conn, asset_res):
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256, width, height, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("P1", "C-001", "photos.P1", asset_res.relpath, asset_res.sha256, 640, 480, "2026-12-12T00:00:00Z"),
            )

        res, _ = ws.transactional_asset_write(
            "C-001", "photos/originals", "scene1.png", photo_bytes, _insert_photo, immutable=True
        )
        expected_sha = res.sha256

    # Reopen on the same directory
    with InvestigationWorkspace(ws_root) as ws2:
        assert ws2.db.schema_version() == len(CORE_MIGRATIONS)
        loaded = ws2.get_case("C-001")
        assert loaded["title"] == "Apartment Burglary"
        assert loaded["rooms_covered"] == ["living_room"]
        assert ws2.allocate_ref("C-001", "notes", "notes.N") == "notes.N3"
        assert ws2.verify_workspace_integrity(raise_on_error=True)["checked_assets"] == 1
        assert ws2.assets.verify_asset("C-001", "photos/originals/scene1.png", expected_sha) is True


def test_c1_strict_case_isolation_and_foreign_keys(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("CASE_A", "Case A")
        ws.create_case("CASE_B", "Case B")

        with ws.db.transaction() as conn:
            conn.execute(
                "INSERT INTO notes (note_id, case_id, ref, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                ("N_A", "CASE_A", "notes.N1", "2026-12-12T00:00:00Z", "2026-12-12T00:00:00Z"),
            )
            conn.execute(
                """
                INSERT INTO context_records (
                    record_id, case_id, ref, category, title, summary, origin, created_at, updated_at
                ) VALUES (?, ?, ?, 'entity', 'Knife', 'Kitchen knife', 'manual', ?, ?)
                """,
                ("CR_A", "CASE_A", "ctx.1", "2026-12-12T00:00:00Z", "2026-12-12T00:00:00Z"),
            )
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256, width, height, created_at
                ) VALUES (?, ?, ?, ?, ?, 100, 100, ?)
                """,
                ("P_A", "CASE_A", "photos.P1", "photos/originals/a.png", "a" * 64, "2026-12-12T00:00:00Z"),
            )
            conn.execute(
                """
                INSERT INTO detection_runs (
                    run_id, case_id, photo_id, backend_type, model_name, status, created_at
                ) VALUES (?, ?, ?, 'stub', 'stub', 'completed', ?)
                """,
                ("RUN_A", "CASE_A", "P_A", "2026-12-12T00:00:00Z"),
            )
            conn.execute(
                """
                INSERT INTO timeline_events (
                    event_id, case_id, ref, event_time, description, created_at, updated_at
                ) VALUES (?, ?, ?, '21:00', 'Entry', ?, ?)
                """,
                ("TL_A", "CASE_A", "timeline.T1", "2026-12-12T00:00:00Z", "2026-12-12T00:00:00Z"),
            )
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    analysis_id, case_id, context_hash, status, gate_status, created_at
                ) VALUES (?, ?, ?, 'success', 'gate_evaluated', ?)
                """,
                ("AN_A", "CASE_A", "b" * 64, "2026-12-12T00:00:00Z"),
            )

        # Cross-case FK on note_revisions must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO note_revisions (
                        revision_id, case_id, note_id, revision_number, text, content_sha256, created_at
                    ) VALUES ('REV1', 'CASE_B', 'N_A', 1, 'Cross-case', 'c', '2026-12-12T00:00:00Z')
                    """
                )

        # Cross-case FK on context_references must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO context_references (
                        link_id, case_id, record_id, target_ref, created_at
                    ) VALUES ('L1', 'CASE_B', 'CR_A', 'notes.N1', '2026-12-12T00:00:00Z')
                    """
                )

        # Cross-case FK on detections must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO detections (
                        detection_id, case_id, run_id, photo_id, ref, class_name, confidence, bbox_json, created_at, updated_at
                    ) VALUES ('D1', 'CASE_B', 'RUN_A', 'P_A', 'photos.P1.d1', 'knife', 0.9, '[0,0,1,1]', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')
                    """
                )

        # Cross-case FK on timeline_sources must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO timeline_sources (
                        source_id, case_id, event_id, source_label, created_at
                    ) VALUES ('TS1', 'CASE_B', 'TL_A', 'witness', '2026-12-12T00:00:00Z')
                    """
                )

        # Cross-case FK on analysis_findings must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO analysis_findings (
                        finding_id, case_id, analysis_id, engine, category_or_rule, severity, summary, reasoning, created_at
                    ) VALUES ('F1', 'CASE_B', 'AN_A', 'tier_a', 'A1', 'low', 'sum', 'reason', '2026-12-12T00:00:00Z')
                    """
                )

        # Invalid nonexistent FK must fail
        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO notes (note_id, case_id, ref, created_at, updated_at) VALUES ('N_X', 'NO_SUCH_CASE', 'notes.N1', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
                )


def test_c1_transaction_rollback_and_asset_cleanup(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("C-ROLL", "Rollback Case")

        # 1. DB-only rollback
        with pytest.raises(RuntimeError, match="boom"):
            with ws.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO notes (note_id, case_id, ref, created_at, updated_at) VALUES ('N1', 'C-ROLL', 'notes.N1', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
                )
                raise RuntimeError("boom")

        conn = ws.db.connect()
        try:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
        finally:
            ws.db._release_connection(conn)

        # 2. transactional_asset_write rolls back both DB and newly written file
        def _failing_cb(conn, asset_res):
            conn.execute(
                "INSERT INTO notes (note_id, case_id, ref, created_at, updated_at) VALUES ('N2', 'C-ROLL', 'notes.N2', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
            )
            raise RuntimeError("db failure after asset write")

        with pytest.raises(RuntimeError, match="db failure"):
            ws.transactional_asset_write(
                "C-ROLL", "photos/originals", "ghost.png", b"data", _failing_cb, immutable=True
            )

        assert not (ws_root / "cases" / "C-ROLL" / "photos" / "originals" / "ghost.png").exists()
        conn = ws.db.connect()
        try:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
        finally:
            ws.db._release_connection(conn)


def test_c1_asset_corruption_and_missing_detection(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("C-INT", "Integrity Case")

        def _insert_photo(conn, asset_res):
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256, width, height, created_at
                ) VALUES ('P1', 'C-INT', 'photos.P1', ?, ?, 10, 10, '2026-12-12T00:00:00Z')
                """,
                (asset_res.relpath, asset_res.sha256),
            )

        res, _ = ws.transactional_asset_write(
            "C-INT", "photos/originals", "p1.png", b"original-bytes", _insert_photo, immutable=True
        )

        # Tamper with file on disk
        res.full_path.write_bytes(b"tampered-bytes")
        with pytest.raises(AssetIntegrityError):
            ws.assets.verify_asset("C-INT", res.relpath, res.sha256)

        report = ws.verify_workspace_integrity()
        assert report["ok"] is False
        assert len(report["asset_failures"]) == 1

        # Remove file completely
        res.full_path.unlink()
        with pytest.raises(AssetIntegrityError):
            ws.verify_workspace_integrity(raise_on_error=True)


def test_c1_duplicates_note_revisions_and_migration(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("C-DUP", "Duplicate Case")
        with pytest.raises(DuplicateIdentifierError):
            ws.create_case("C-DUP", "Duplicate Case Again")
        with pytest.raises(RecordNotFoundError):
            ws.get_case("NO_SUCH")

        with ws.db.transaction() as conn:
            conn.execute(
                "INSERT INTO notes (note_id, case_id, ref, current_revision, created_at, updated_at) VALUES ('N1', 'C-DUP', 'notes.N1', 2, '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO note_revisions (revision_id, case_id, note_id, revision_number, text, content_sha256, created_at) VALUES ('R1', 'C-DUP', 'N1', 1, 'First text', ?, '2026-12-12T00:00:00Z')",
                (compute_sha256_bytes(b"First text"),),
            )
            conn.execute(
                "INSERT INTO note_revisions (revision_id, case_id, note_id, revision_number, text, content_sha256, created_at) VALUES ('R2', 'C-DUP', 'N1', 2, 'Second text', ?, '2026-12-12T00:01:00Z')",
                (compute_sha256_bytes(b"Second text"),),
            )

        with pytest.raises(IntegrityViolationError):
            with ws.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO notes (note_id, case_id, ref, created_at, updated_at) VALUES ('N2', 'C-DUP', 'notes.N1', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
                )

        # Incremental Migration N+1 preserves existing rows
        next_ver = len(CORE_MIGRATIONS) + 1
        mig_next = Migration(
            version=next_ver,
            name="test_tags",
            sql="CREATE TABLE test_tags (tag_id TEXT PRIMARY KEY, label TEXT NOT NULL);",
        )
        new_ver = ws.db.migrate((*CORE_MIGRATIONS, mig_next))
        assert new_ver == next_ver

        conn = ws.db.connect()
        try:
            revs = conn.execute(
                "SELECT revision_number, text, content_sha256 FROM note_revisions WHERE note_id = 'N1' ORDER BY revision_number"
            ).fetchall()
            assert len(revs) == 2
            assert revs[0]["content_sha256"] != revs[1]["content_sha256"]
        finally:
            ws.db._release_connection(conn)

        # Checksum mismatch on already-applied migration raises MigrationError
        bad_mig_next = Migration(
            version=next_ver,
            name="test_tags",
            sql="CREATE TABLE test_tags (tag_id TEXT PRIMARY KEY, changed TEXT);",
        )
        with pytest.raises(MigrationError):
            ws.db.migrate((*CORE_MIGRATIONS, bad_mig_next))


def test_c1_backup_restore_and_path_security(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    backup_dir = tmp_path / "backup"
    restored_root = tmp_path / "restored"

    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("C-BAK", "Backup Case")

        # Path security checks
        for bad in ("../escape", "C:\\abs\\file.png", "/etc/passwd", "bad\x00name.png"):
            with pytest.raises(PathSecurityError):
                ws.assets.resolve_asset_path("C-BAK", bad)

        def _insert_photo(conn, asset_res):
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, case_id, ref, original_relpath, sha256, width, height, created_at
                ) VALUES ('P1', 'C-BAK', 'photos.P1', ?, ?, 20, 20, '2026-12-12T00:00:00Z')
                """,
                (asset_res.relpath, asset_res.sha256),
            )

        res, _ = ws.transactional_asset_write(
            "C-BAK", "photos/originals", "img.png", b"img-payload", _insert_photo, immutable=True
        )

        # Immutable original overwrite refused
        with pytest.raises(AssetIntegrityError):
            ws.assets.write_asset("C-BAK", "photos/originals", "img.png", b"overwrite", immutable=True)

        # Immutable original deletion refused
        with pytest.raises(AssetIntegrityError):
            ws.assets.delete_asset_if_exists("C-BAK", res.relpath)

        ws.create_backup(backup_dir)

    # Restore cleanly
    with InvestigationWorkspace.restore_backup(backup_dir, restored_root) as restored:
        assert restored.get_case("C-BAK")["title"] == "Backup Case"
        assert restored.verify_workspace_integrity(raise_on_error=True)["checked_assets"] == 1
        assert (restored_root / "cases" / "C-BAK" / "photos" / "originals" / "img.png").read_bytes() == b"img-payload"

    # Tamper with backed-up asset and verify BackupError
    tamper_target = backup_dir / "cases" / "C-BAK" / "photos" / "originals" / "img.png"
    tamper_target.write_bytes(b"corrupted")
    with pytest.raises(BackupError):
        InvestigationWorkspace.restore_backup(backup_dir, tmp_path / "restored_bad")


def test_c1_concurrent_independent_connection_allocate_ref_and_wal_readers(tmp_path: Path) -> None:
    import threading
    from src.persistence.database import DatabaseManager

    ws_root = tmp_path / "ws"
    with InvestigationWorkspace(ws_root) as ws:
        ws.create_case("C-CONC", "Concurrency Case")
        db_path = ws.db.db_path

    num_writers = 8
    allocs_per_writer = 25
    barrier = threading.Barrier(num_writers + 1)
    stop_readers = threading.Event()
    errors: list[BaseException] = []
    allocated: list[str] = []
    lock = threading.Lock()

    def _writer_worker() -> None:
        mgr = DatabaseManager(db_path)
        try:
            barrier.wait(timeout=10.0)
            local_refs: list[str] = []
            for _ in range(allocs_per_writer):
                with mgr.transaction(immediate=True) as conn:
                    local_refs.append(mgr.allocate_ref(conn, "C-CONC", "note", "notes.N"))
            with lock:
                allocated.extend(local_refs)
        except BaseException as exc:
            with lock:
                errors.append(exc)
        finally:
            mgr.close()

    def _reader_worker() -> None:
        mgr = DatabaseManager(db_path)
        try:
            barrier.wait(timeout=10.0)
            while not stop_readers.is_set():
                conn = mgr.connect()
                try:
                    row = conn.execute("SELECT title FROM cases WHERE case_id = ?", ("C-CONC",)).fetchone()
                    assert row is not None and row["title"] == "Concurrency Case"
                finally:
                    mgr._release_connection(conn)
        except BaseException as exc:
            with lock:
                errors.append(exc)
        finally:
            mgr.close()

    writers = [threading.Thread(target=_writer_worker) for _ in range(num_writers)]
    reader = threading.Thread(target=_reader_worker)
    reader.start()
    for t in writers:
        t.start()
    for t in writers:
        t.join(timeout=30.0)
    stop_readers.set()
    reader.join(timeout=10.0)

    assert not errors, f"Concurrent errors: {errors}"
    expected_refs = {f"notes.N{i}" for i in range(1, num_writers * allocs_per_writer + 1)}
    assert len(allocated) == num_writers * allocs_per_writer
    assert set(allocated) == expected_refs

    with InvestigationWorkspace(ws_root) as ws_check:
        conn = ws_check.db.connect()
        try:
            row = conn.execute(
                "SELECT next_value FROM case_counters WHERE case_id = ? AND counter_key = ?",
                ("C-CONC", "note"),
            ).fetchone()
            assert row is not None and int(row["next_value"]) == 201
        finally:
            ws_check.db._release_connection(conn)
