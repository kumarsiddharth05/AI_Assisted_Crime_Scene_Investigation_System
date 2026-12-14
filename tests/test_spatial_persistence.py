"""Offline tests for Module 3 Phase S3 (Migration 3, SpatialRepository, SpatialMappingService)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.case_context import CaseContextService, VisualPersistenceBridge
from src.persistence import InvestigationWorkspace
from src.persistence.database import DatabaseManager
from src.persistence.exceptions import AssetIntegrityError, DatabaseError
from src.persistence.migrations import CORE_MIGRATIONS
from src.spatial.coordinates import (
    CanonicalImagePoint,
    Correspondence,
    PlanePoint,
    build_rectangular_plane_corners,
)
from src.spatial.exceptions import (
    RevisionConflictError,
    SpatialIntegrityError,
    SpatialPersistenceError,
)
from src.spatial.service import SpatialMappingService
from src.spatial.web_server import build_synthetic_demo_scene
from src.yolo import StubDetectorBackend, StubSAM3Worker, load_vocabulary


def _corrs_from_scene(scene) -> list[Correspondence]:
    plane_corners = build_rectangular_plane_corners(scene.plane_width_m, scene.plane_length_m, unit="meters")
    return [
        Correspondence(CanonicalImagePoint(u, v), plane_corners[i], label=f"C{i}")
        for i, (u, v) in enumerate(scene.corners_uv)
    ]


def test_s3_migration_v2_to_v3_upgrade_preserves_existing_data(tmp_path: Path) -> None:
    assert len(CORE_MIGRATIONS) >= 3
    assert [m.version for m in CORE_MIGRATIONS[:3]] == [1, 2, 3]
    ws_root = tmp_path / "ws"

    # Initialize strictly at v2 first and populate existing data
    db_path = ws_root / "investigation.db"
    ws_root.mkdir(parents=True, exist_ok=True)
    mgr_v2 = DatabaseManager(db_path, auto_migrate=False)
    mgr_v2.migrate(CORE_MIGRATIONS[:2])
    assert mgr_v2.schema_version() == 2
    with mgr_v2.transaction(immediate=True) as conn:
        conn.execute(
            "INSERT INTO cases (case_id, title, status, created_at, updated_at) VALUES ('C-UPG', 'Upgrade Case', 'active', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO notes (note_id, case_id, ref, note_type, current_revision, created_at, updated_at) VALUES ('C-UPG::N1', 'C-UPG', 'notes.N1', 'observation', 1, '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO note_revisions (revision_id, case_id, note_id, revision_number, text, content_sha256, created_at) VALUES ('C-UPG::N1.r1', 'C-UPG', 'C-UPG::N1', 1, 'Preserved note.', 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', '2026-12-12T00:00:00Z')"
        )
    mgr_v2.close()

    # Open with full InvestigationWorkspace (migrates v2 -> latest preserving v1/v2 checksums & rows)
    with InvestigationWorkspace(ws_root) as ws:
        assert ws.db.schema_version() == len(CORE_MIGRATIONS)
        assert ws.get_case("C-UPG")["title"] == "Upgrade Case"
        ctx = CaseContextService(ws)
        assert ctx.list_notes("C-UPG")[0].current_content == "Preserved note."


def test_s3_revisions_read_time_staleness_and_immutability(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene1 = build_synthetic_demo_scene(exif_orientation=1)
    scene2 = build_synthetic_demo_scene(exif_orientation=6)
    img1_path = tmp_path / "p1.png"
    img2_path = tmp_path / "p2.png"
    img1_path.write_bytes(scene1.png_bytes)
    img2_path.write_bytes(scene2.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-STALE", "Staleness Graph Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo_svc.register_photo("C-STALE", img1_path, room="study")
        p2 = yolo_svc.register_photo("C-STALE", img2_path, room="study")
        vocab = load_vocabulary()
        sam1 = yolo_svc.run_sam3_worker("C-STALE", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False)
        yolo_svc.confirm_detection("C-STALE", sam1.candidates[0].ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("C-STALE", sam1.candidates[0].ref, label="Knife")

        sp = SpatialMappingService(ws)
        plane, pl_r1 = sp.create_plane("C-STALE", name="Study Floor", room="study", width_m=4.0, length_m=3.0, confirm=True)
        assert pl_r1.plane_revision_id == "PL1.R1"

        corrs1 = _corrs_from_scene(scene1)
        corrs2 = _corrs_from_scene(scene2)
        cal1, cal1_r1 = sp.create_calibration_draft("C-STALE", photo_id=p1.photo_id, plane_id=plane.plane_id, correspondences=corrs1)
        cal1_r1_conf, asset1 = sp.confirm_calibration_revision("C-STALE", cal1_r1.calibration_revision_id, pixels_per_unit=100.0)
        assert cal1_r1_conf.confirmation_status == "confirmed"
        assert asset1.asset_type == "rectified"

        cal2, cal2_r1 = sp.create_calibration_draft("C-STALE", photo_id=p2.photo_id, plane_id=plane.plane_id, correspondences=corrs2)
        cal2_r1_conf, _ = sp.confirm_calibration_revision("C-STALE", cal2_r1.calibration_revision_id, pixels_per_unit=100.0)

        # Confirm POS1 on P1, POS2 on P2, and POS3 on P1 -> save MEAS1
        u1, v1 = scene1.detections["d1"].anchor_uv
        u2, v2 = scene1.detections["d2"].anchor_uv
        pos1, pos1_r1 = sp.create_position_draft("C-STALE", evidence_id=ev1.ref, calibration_revision_id=cal1_r1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        pos1_r1_conf = sp.confirm_position_revision("C-STALE", pos1_r1.position_revision_id)

        pos2, pos2_r1 = sp.create_position_draft("C-STALE", evidence_id=ev1.ref, calibration_revision_id=cal2_r1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        pos2_r1_conf = sp.confirm_position_revision("C-STALE", pos2_r1.position_revision_id)

        pos3, pos3_r1 = sp.create_position_draft("C-STALE", evidence_id=ev1.ref, calibration_revision_id=cal1_r1_conf.calibration_revision_id, image_u=u2, image_v=v2)
        pos3_r1_conf = sp.confirm_position_revision("C-STALE", pos3_r1.position_revision_id)

        meas1 = sp.save_measurement("C-STALE", pos1_r1_conf.position_revision_id, pos3_r1_conf.position_revision_id)
        assert sp.evaluate_measurement_status("C-STALE", meas1.measurement_id).is_current is True

        # Confirming CAL1.R2 makes POS1.R1 & MEAS1 stale, while POS2.R1 (on P2) stays current!
        _, cal1_r2 = sp.create_calibration_draft("C-STALE", photo_id=p1.photo_id, plane_id=plane.plane_id, correspondences=corrs1, calibration_id=cal1.calibration_id)
        cal1_r2_conf, _ = sp.confirm_calibration_revision("C-STALE", cal1_r2.calibration_revision_id, pixels_per_unit=100.0)
        assert sp.evaluate_position_status("C-STALE", pos1_r1_conf.position_revision_id).is_current is False
        assert sp.evaluate_measurement_status("C-STALE", meas1.measurement_id).is_current is False
        assert sp.evaluate_position_status("C-STALE", pos2_r1_conf.position_revision_id).is_current is True

        # Recalculation draft stays non-authoritative until confirmed
        recalc_r2 = sp.create_recalculation_draft("C-STALE", pos1.position_id, cal1_r2_conf.calibration_revision_id)
        assert recalc_r2.confirmation_status == "draft"
        assert sp.repo.get_position("C-STALE", pos1.position_id).current_revision_id == pos1_r1_conf.position_revision_id

        # Mutating confirmed calibration revision rejected
        with pytest.raises(RevisionConflictError):
            sp.add_checkpoint_to_draft("C-STALE", cal1_r2_conf.calibration_revision_id, Correspondence(CanonicalImagePoint(320.0, 240.0), PlanePoint(2.0, 1.5)))

        # Confirming PL1.R2 makes CAL1, CAL2, POS1, POS2, and MEAS1 all stale while preserving .R1 history
        sp.create_plane_revision("C-STALE", plane.plane_id, calibration_state="metric_calibrated", width_m=4.5, length_m=3.2, confirm=True)
        assert sp.evaluate_calibration_status("C-STALE", cal1_r2_conf.calibration_revision_id).is_current is False
        assert sp.evaluate_calibration_status("C-STALE", cal2_r1_conf.calibration_revision_id).is_current is False
        assert sp.evaluate_position_status("C-STALE", pos2_r1_conf.position_revision_id).is_current is False
        assert len(sp.repo.list_plane_revisions("C-STALE", plane.plane_id)) == 2


def test_s3_failure_injection_rollback_and_preexisting_asset_protection(tmp_path: Path, monkeypatch) -> None:
    ws_root = tmp_path / "ws"
    scene = build_synthetic_demo_scene(exif_orientation=1)
    img_path = tmp_path / "p1.png"
    img_path.write_bytes(scene.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-ROLL", "Rollback Case")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo_svc.register_photo("C-ROLL", img_path)
        vocab = load_vocabulary()
        sam = yolo_svc.run_sam3_worker("C-ROLL", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False)
        yolo_svc.confirm_detection("C-ROLL", sam.candidates[0].ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("C-ROLL", sam.candidates[0].ref, label="Wallet")

        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane("C-ROLL", name="Room", width_m=4.0, length_m=3.0, confirm=True)
        corrs = _corrs_from_scene(scene)
        cal, cal_r1 = sp.create_calibration_draft("C-ROLL", photo_id=p1.photo_id, plane_id=plane.plane_id, correspondences=corrs)
        cal_r1_conf, asset1 = sp.confirm_calibration_revision("C-ROLL", cal_r1.calibration_revision_id, pixels_per_unit=100.0)
        asset1_path = ws.assets.resolve_asset_path("C-ROLL", asset1.relpath)
        asset1_bytes = asset1_path.read_bytes()

        # Inject hash mismatch during CAL1.R2 confirmation -> cleans up R2 file, R1 asset intact
        _, cal_r2 = sp.create_calibration_draft("C-ROLL", photo_id=p1.photo_id, plane_id=plane.plane_id, correspondences=corrs, calibration_id=cal.calibration_id)
        monkeypatch.setattr("src.spatial.service.compute_sha256_file", lambda _p: "0" * 64)
        with pytest.raises(SpatialIntegrityError):
            sp.confirm_calibration_revision("C-ROLL", cal_r2.calibration_revision_id, pixels_per_unit=100.0)
        monkeypatch.undo()
        assert not (ws.assets.get_case_dir("C-ROLL") / "spatial" / "rectified" / f"{cal_r2.calibration_revision_id}_rectified.png").exists()
        assert asset1_path.read_bytes() == asset1_bytes

        # Inject DB error after rectified PNG write -> cleans up R2 PNG & rolls back DB, R1 intact
        orig_tx = ws.db.transaction
        monkeypatch.setattr(ws.db, "transaction", lambda *a, **kw: (_ for _ in ()).throw(DatabaseError("Injected DB err")))
        with pytest.raises(DatabaseError):
            sp.confirm_calibration_revision("C-ROLL", cal_r2.calibration_revision_id, pixels_per_unit=100.0)
        monkeypatch.setattr(ws.db, "transaction", orig_tx)
        assert not (ws.assets.get_case_dir("C-ROLL") / "spatial" / "rectified" / f"{cal_r2.calibration_revision_id}_rectified.png").exists()
        assert len(sp.repo.list_spatial_assets("C-ROLL")) == 1
        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True


def test_s3_case_isolation_and_concurrent_spatial_id_allocation(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    scene = build_synthetic_demo_scene(exif_orientation=1)
    img_path = tmp_path / "p1.png"
    img_path.write_bytes(scene.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("CASE-A", "Case A")
        ctx_svc.create_case("CASE-B", "Case B")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p_a = yolo_svc.register_photo("CASE-A", img_path)
        sp = SpatialMappingService(ws)
        pl_b, _ = sp.create_plane("CASE-B", name="B Floor", width_m=4.0, length_m=3.0, confirm=True)

        # Cross-case calibration rejected
        with pytest.raises(SpatialPersistenceError):
            sp.create_calibration_draft("CASE-B", photo_id=p_a.photo_id, plane_id=pl_b.plane_id, correspondences=_corrs_from_scene(scene))

        db_path = ws.db.db_path

    # Concurrent independent-connection PL#/CAL#/POS# counter allocations
    barrier = threading.Barrier(6)
    allocated: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _worker() -> None:
        mgr = DatabaseManager(db_path)
        try:
            barrier.wait(timeout=10.0)
            local = []
            for _ in range(15):
                with mgr.transaction(immediate=True) as conn:
                    local.append(mgr.allocate_ref(conn, "CASE-A", "spatial_plane", "PL"))
            with lock:
                allocated.extend(local)
        except BaseException as exc:
            with lock:
                errors.append(exc)
        finally:
            mgr.close()

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)

    assert not errors
    assert len(allocated) == 90 and len(set(allocated)) == 90


def test_s3_backup_restore_restart_and_integrity_diagnostics(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    backup_dir = tmp_path / "backup"
    restored_root = tmp_path / "restored"
    scene = build_synthetic_demo_scene(exif_orientation=1)
    img_path = tmp_path / "p1.png"
    img_path.write_bytes(scene.png_bytes)

    with InvestigationWorkspace(ws_root) as ws:
        ctx_svc = CaseContextService(ws)
        ctx_svc.create_case("C-BAK", "Spatial Backup")
        bridge = VisualPersistenceBridge(ws, ctx_svc)
        yolo_svc = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo_svc.register_photo("C-BAK", img_path)
        vocab = load_vocabulary()
        sam = yolo_svc.run_sam3_worker("C-BAK", p1.photo_id, StubSAM3Worker(vocab), vocabulary=vocab, generate_preview=False)
        yolo_svc.confirm_detection("C-BAK", sam.candidates[0].ref)
        ev1, _ = yolo_svc.promote_detection_to_evidence("C-BAK", sam.candidates[0].ref, label="Knife")

        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane("C-BAK", name="Floor", width_m=4.0, length_m=3.0, confirm=True)
        _, cal_r1 = sp.create_calibration_draft("C-BAK", photo_id=p1.photo_id, plane_id=plane.plane_id, correspondences=_corrs_from_scene(scene))
        cal_r1_conf, asset = sp.confirm_calibration_revision("C-BAK", cal_r1.calibration_revision_id, pixels_per_unit=100.0)
        u1, v1 = scene.detections["d1"].anchor_uv
        _, pos_r1 = sp.create_position_draft("C-BAK", evidence_id=ev1.ref, calibration_revision_id=cal_r1_conf.calibration_revision_id, image_u=u1, image_v=v1)
        pos_r1_conf = sp.confirm_position_revision("C-BAK", pos_r1.position_revision_id)
        sp.select_export_position("C-BAK", ev1.ref, pos_r1_conf.position_revision_id)

        assert ws.verify_workspace_integrity(raise_on_error=True)["ok"] is True
        assert sp.diagnose_spatial_integrity("C-BAK").ok is True
        ws.create_backup(backup_dir)

        # Untracked orphan file detected without deleting valid data
        orphan = ws.assets.get_case_dir("C-BAK") / "spatial" / "rectified" / "orphan.png"
        orphan.write_bytes(b"orphan")
        diag = sp.diagnose_spatial_integrity("C-BAK")
        assert diag.ok is False and "spatial/rectified/orphan.png" in diag.orphan_files

        # Tampering with tracked spatial asset detected by verify_workspace_integrity
        rect_path = ws.assets.resolve_asset_path("C-BAK", asset.relpath)
        rect_path.write_bytes(b"corrupted")
        rep = ws.verify_workspace_integrity()
        assert rep["ok"] is False
        assert any(f["type"] == "spatial_asset" for f in rep["asset_failures"])

    # Clean backup restores cleanly across restart
    with InvestigationWorkspace.restore_backup(backup_dir, restored_root) as ws_restored:
        assert ws_restored.verify_workspace_integrity(raise_on_error=True)["ok"] is True
        sp_re = SpatialMappingService(ws_restored)
        assert len(sp_re.repo.list_planes("C-BAK")) == 1
        assert len(sp_re.repo.list_export_selections("C-BAK")) == 1
        assert sp_re.diagnose_spatial_integrity("C-BAK").ok is True


def _seed_race_case(ws_root: Path, case_id: str, tmp_path: Path):
    scene = build_synthetic_demo_scene(exif_orientation=1)
    p_img = tmp_path / f"{case_id}_p1.png"
    p_img.write_bytes(scene.png_bytes)
    with InvestigationWorkspace(ws_root) as ws:
        ctx = CaseContextService(ws)
        ctx.create_case(case_id, f"Race Case {case_id}")
        bridge = VisualPersistenceBridge(ws, ctx)
        yolo = bridge.create_detection_service(StubDetectorBackend())
        p1 = yolo.register_photo(case_id, p_img, room="study")
        ev1, _ = yolo.create_manual_evidence(case_id, label="Knife", photo_refs=[p1.ref])
    return scene, p1.photo_id, ev1.ref


def test_s3_concurrent_same_revision_confirmation_race(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_same_race"
    scene, photo_id, ev_ref = _seed_race_case(ws_root, "C-RACE1", tmp_path)
    corrs = _corrs_from_scene(scene)
    u1, v1 = scene.detections["d1"].anchor_uv

    def _run_race(fn):
        barrier = threading.Barrier(2)
        results: list[tuple[str, object]] = []
        lock = threading.Lock()

        def _worker(idx: int):
            with InvestigationWorkspace(ws_root) as ws_w:
                sp_w = SpatialMappingService(ws_w)
                barrier.wait(timeout=10.0)
                try:
                    res = fn(sp_w, idx)
                    with lock:
                        results.append(("ok", res))
                except Exception as exc:
                    with lock:
                        results.append(("err", exc))

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        assert len(results) == 2
        oks = [r for k, r in results if k == "ok"]
        errs = [r for k, r in results if k == "err"]
        assert len(oks) == 1, f"Expected 1 winner, got results={results}"
        assert len(errs) == 1 and isinstance(errs[0], RevisionConflictError), f"Expected RevisionConflictError, got {errs}"

    # 1. Plane PL1.R1 same-revision race
    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        plane, pl_r1 = sp.create_plane("C-RACE1", name="Floor", width_m=4.0, length_m=3.0, confirm=False)
    _run_race(lambda sp_w, _i: sp_w.confirm_plane_revision("C-RACE1", pl_r1.plane_revision_id))

    # 2. Calibration CAL1.R1 same-revision race
    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        cal, cal_r1 = sp.create_calibration_draft("C-RACE1", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs)
    _run_race(lambda sp_w, _i: sp_w.confirm_calibration_revision("C-RACE1", cal_r1.calibration_revision_id, pixels_per_unit=100.0))

    # 3. Position POS1.R1 same-revision race
    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        pos, pos_r1 = sp.create_position_draft(
            "C-RACE1",
            evidence_id=ev_ref,
            calibration_revision_id=cal_r1.calibration_revision_id,
            image_u=u1,
            image_v=v1,
            plane_membership_confirmed=True,
        )
    _run_race(lambda sp_w, _i: sp_w.confirm_position_revision("C-RACE1", pos_r1.position_revision_id))

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        assert len([r for r in sp.repo.list_plane_revisions("C-RACE1", plane.plane_id) if r.status == "confirmed"]) == 1
        assert len([r for r in sp.repo.list_calibration_revisions("C-RACE1", cal.calibration_id) if r.confirmation_status == "confirmed"]) == 1
        assert len([r for r in sp.repo.list_position_revisions("C-RACE1", pos.position_id) if r.confirmation_status == "confirmed"]) == 1
        assert sp.diagnose_spatial_integrity("C-RACE1").ok is True


def test_s3_concurrent_competing_drafts_confirmation_race(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_competing_race"
    scene, photo_id, ev_ref = _seed_race_case(ws_root, "C-RACE2", tmp_path)
    corrs = _corrs_from_scene(scene)
    u1, v1 = scene.detections["d1"].anchor_uv

    def _race_two(fn_a, fn_b):
        barrier = threading.Barrier(2)
        outcomes: list[tuple[str, object]] = []
        lock = threading.Lock()

        def _w(fn):
            with InvestigationWorkspace(ws_root) as ws_w:
                sp_w = SpatialMappingService(ws_w)
                barrier.wait(timeout=10.0)
                try:
                    res = fn(sp_w)
                    with lock:
                        outcomes.append(("ok", res))
                except Exception as exc:
                    with lock:
                        outcomes.append(("err", exc))

        t1 = threading.Thread(target=_w, args=(fn_a,))
        t2 = threading.Thread(target=_w, args=(fn_b,))
        t1.start()
        t2.start()
        t1.join(timeout=20.0)
        t2.join(timeout=20.0)
        assert all(k == "ok" for k, _ in outcomes), f"Unexpected errors in competing-draft race: {outcomes}"

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane("C-RACE2", name="Floor", width_m=4.0, length_m=3.0, confirm=True)
        pl_r2 = sp.create_plane_revision("C-RACE2", plane.plane_id, calibration_state="metric_calibrated", width_m=4.1, length_m=3.0)
        pl_r3 = sp.create_plane_revision("C-RACE2", plane.plane_id, calibration_state="metric_calibrated", width_m=4.2, length_m=3.0)

    _race_two(
        lambda s: s.confirm_plane_revision("C-RACE2", pl_r2.plane_revision_id),
        lambda s: s.confirm_plane_revision("C-RACE2", pl_r3.plane_revision_id),
    )

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        revs = sp.repo.list_plane_revisions("C-RACE2", plane.plane_id)
        confirmed = [r for r in revs if r.status == "confirmed"]
        assert len(revs) == 3 and len(confirmed) == 1
        assert sp.repo.list_planes("C-RACE2")[0].current_revision_id == confirmed[0].plane_revision_id

        cal, cal_r1 = sp.create_calibration_draft("C-RACE2", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs)
        sp.confirm_calibration_revision("C-RACE2", cal_r1.calibration_revision_id, pixels_per_unit=100.0)
        _, cal_r2 = sp.create_calibration_draft("C-RACE2", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs, calibration_id=cal.calibration_id)
        _, cal_r3 = sp.create_calibration_draft("C-RACE2", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs, calibration_id=cal.calibration_id)

    _race_two(
        lambda s: s.confirm_calibration_revision("C-RACE2", cal_r2.calibration_revision_id, pixels_per_unit=100.0),
        lambda s: s.confirm_calibration_revision("C-RACE2", cal_r3.calibration_revision_id, pixels_per_unit=100.0),
    )

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        crevs = sp.repo.list_calibration_revisions("C-RACE2", cal.calibration_id)
        cconf = [r for r in crevs if r.confirmation_status == "confirmed"]
        assert len(crevs) == 3 and len(cconf) == 1
        assert sp.repo.list_calibrations("C-RACE2")[0].current_revision_id == cconf[0].calibration_revision_id

        pos, pos_r1 = sp.create_position_draft(
            "C-RACE2", evidence_id=ev_ref, calibration_revision_id=cconf[0].calibration_revision_id,
            image_u=u1, image_v=v1, plane_membership_confirmed=True,
        )
        sp.confirm_position_revision("C-RACE2", pos_r1.position_revision_id)
        _, pos_r2 = sp.create_position_draft(
            "C-RACE2", evidence_id=ev_ref, calibration_revision_id=cconf[0].calibration_revision_id,
            image_u=u1 + 2.0, image_v=v1, plane_membership_confirmed=True, position_id=pos.position_id,
        )
        _, pos_r3 = sp.create_position_draft(
            "C-RACE2", evidence_id=ev_ref, calibration_revision_id=cconf[0].calibration_revision_id,
            image_u=u1 + 4.0, image_v=v1, plane_membership_confirmed=True, position_id=pos.position_id,
        )

    _race_two(
        lambda s: s.confirm_position_revision("C-RACE2", pos_r2.position_revision_id),
        lambda s: s.confirm_position_revision("C-RACE2", pos_r3.position_revision_id),
    )

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        prevs = sp.repo.list_position_revisions("C-RACE2", pos.position_id)
        pconf = [r for r in prevs if r.confirmation_status == "confirmed"]
        assert len(prevs) == 3 and len(pconf) == 1
        assert sp.repo.list_positions("C-RACE2")[0].current_revision_id == pconf[0].position_revision_id
        assert sp.diagnose_spatial_integrity("C-RACE2").ok is True


def test_s3_concurrent_parent_vs_child_dependency_race(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_dep_race"
    scene, photo_id, ev_ref = _seed_race_case(ws_root, "C-RACE3", tmp_path)
    corrs = _corrs_from_scene(scene)
    u1, v1 = scene.detections["d1"].anchor_uv

    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        plane, _ = sp.create_plane("C-RACE3", name="Floor", width_m=4.0, length_m=3.0, confirm=True)
        cal, cal_r1 = sp.create_calibration_draft("C-RACE3", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs)
        sp.confirm_calibration_revision("C-RACE3", cal_r1.calibration_revision_id, pixels_per_unit=100.0)
        _, cal_r2 = sp.create_calibration_draft("C-RACE3", photo_id=photo_id, plane_id=plane.plane_id, correspondences=corrs, calibration_id=cal.calibration_id)
        pos, pos_r1 = sp.create_position_draft(
            "C-RACE3", evidence_id=ev_ref, calibration_revision_id=cal_r1.calibration_revision_id,
            image_u=u1, image_v=v1, plane_membership_confirmed=True,
        )

    barrier = threading.Barrier(2)
    pos_outcome: list[tuple[str, object]] = []
    cal_outcome: list[tuple[str, object]] = []

    def _confirm_pos():
        with InvestigationWorkspace(ws_root) as ws_w:
            sp_w = SpatialMappingService(ws_w)
            barrier.wait(timeout=10.0)
            try:
                pos_outcome.append(("ok", sp_w.confirm_position_revision("C-RACE3", pos_r1.position_revision_id)))
            except Exception as exc:
                pos_outcome.append(("err", exc))

    def _confirm_cal():
        with InvestigationWorkspace(ws_root) as ws_w:
            sp_w = SpatialMappingService(ws_w)
            barrier.wait(timeout=10.0)
            try:
                cal_outcome.append(("ok", sp_w.confirm_calibration_revision("C-RACE3", cal_r2.calibration_revision_id, pixels_per_unit=100.0)))
            except Exception as exc:
                cal_outcome.append(("err", exc))

    t_pos = threading.Thread(target=_confirm_pos)
    t_cal = threading.Thread(target=_confirm_cal)
    t_pos.start()
    t_cal.start()
    t_pos.join(timeout=20.0)
    t_cal.join(timeout=20.0)

    assert len(cal_outcome) == 1 and cal_outcome[0][0] == "ok"
    assert len(pos_outcome) == 1
    with InvestigationWorkspace(ws_root) as ws:
        sp = SpatialMappingService(ws)
        if pos_outcome[0][0] == "ok":
            # Position committed before CAL1.R2 superseded CAL1.R1 -> read-time status must be stale
            st = sp.repo.evaluate_position_status("C-RACE3", pos_r1.position_revision_id)
            assert st.is_current is False and any("superseded" in r for r in st.stale_reasons)
        else:
            # CAL1.R2 committed first -> position confirmation must fail cleanly with RevisionConflictError
            assert isinstance(pos_outcome[0][1], RevisionConflictError)
        assert sp.diagnose_spatial_integrity("C-RACE3").ok is True
