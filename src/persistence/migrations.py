"""Versioned SQLite schema migrations with checksum verification."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Migration:
    """Immutable SQLite schema migration definition."""

    version: int
    name: str
    sql: str


def compute_migration_checksum(sql: str) -> str:
    """Compute deterministic SHA-256 checksum for a migration SQL script."""
    normalized = sql.strip().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


SCHEMA_MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    checksum TEXT NOT NULL
);
"""

_MIGRATION_001_SQL = """
CREATE TABLE cases (
    case_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    case_type TEXT,
    description TEXT,
    location TEXT,
    investigator TEXT,
    incident_start TEXT,
    incident_end TEXT,
    rooms_covered_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed', 'archived')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE case_counters (
    case_id TEXT NOT NULL,
    counter_key TEXT NOT NULL,
    next_value INTEGER NOT NULL CHECK (next_value >= 1),
    PRIMARY KEY (case_id, counter_key),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE notes (
    note_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    note_type TEXT NOT NULL DEFAULT 'observation',
    current_revision INTEGER NOT NULL DEFAULT 1 CHECK (current_revision >= 1),
    created_by TEXT NOT NULL DEFAULT 'investigator',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, note_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE note_revisions (
    revision_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    note_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
    text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    author TEXT NOT NULL DEFAULT 'investigator',
    change_reason TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, revision_id),
    UNIQUE (case_id, note_id, revision_number),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);

CREATE TABLE context_records (
    record_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN ('entity', 'location', 'relationship', 'claim', 'observation', 'constraint', 'other')
    ),
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('manual', 'extracted', 'imported')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'superseded', 'rejected', 'archived')
    ),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL DEFAULT 'investigator',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, record_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE context_references (
    link_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    target_ref TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'supports',
    created_at TEXT NOT NULL,
    UNIQUE (case_id, record_id, target_ref, relation),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, record_id) REFERENCES context_records(case_id, record_id) ON DELETE RESTRICT
);

CREATE TABLE extraction_runs (
    extraction_run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    note_id TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE (case_id, extraction_run_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, note_id) REFERENCES notes(case_id, note_id) ON DELETE RESTRICT
);

CREATE TABLE extraction_candidates (
    candidate_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    extraction_run_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    source_ref TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        review_status IN ('pending', 'accepted', 'rejected', 'edited')
    ),
    reviewed_by TEXT,
    review_reason TEXT,
    accepted_record_id TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    UNIQUE (case_id, candidate_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, extraction_run_id) REFERENCES extraction_runs(case_id, extraction_run_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, accepted_record_id) REFERENCES context_records(case_id, record_id) ON DELETE RESTRICT
);

CREATE TABLE photos (
    photo_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    original_relpath TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    exif_orientation INTEGER,
    room TEXT,
    view TEXT,
    captured_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, photo_id),
    UNIQUE (case_id, ref),
    UNIQUE (case_id, sha256),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE detection_runs (
    run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    backend_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    status TEXT NOT NULL,
    preview_relpath TEXT,
    request_id TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE (case_id, run_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT
);

CREATE TABLE detections (
    detection_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    class_name TEXT NOT NULL,
    canonical_label TEXT,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    bbox_json TEXT NOT NULL,
    disposition TEXT NOT NULL DEFAULT 'unreviewed' CHECK (
        disposition IN ('unreviewed', 'confirmed', 'dismissed')
    ),
    dismissal_reason TEXT,
    mask_relpath TEXT,
    mask_sha256 TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, detection_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, run_id) REFERENCES detection_runs(case_id, run_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT
);

CREATE TABLE detection_reviews (
    review_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    detection_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('confirmed', 'dismissed', 'corrected', 'unreviewed')),
    reason TEXT,
    actor TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, review_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, detection_id) REFERENCES detections(case_id, detection_id) ON DELETE RESTRICT
);

CREATE TABLE evidence (
    evidence_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    label TEXT NOT NULL,
    description TEXT,
    creation_source TEXT NOT NULL,
    primary_photo_ref TEXT,
    primary_det_ref TEXT,
    photo_refs_json TEXT NOT NULL DEFAULT '[]',
    det_refs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, evidence_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE timeline_events (
    event_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    ref TEXT NOT NULL,
    event_time TEXT NOT NULL,
    time_end TEXT,
    temporal_precision TEXT NOT NULL DEFAULT 'exact' CHECK (
        temporal_precision IN ('exact', 'approximate', 'window', 'unknown')
    ),
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'disputed', 'superseded', 'archived')
    ),
    created_by TEXT NOT NULL DEFAULT 'investigator',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (case_id, event_id),
    UNIQUE (case_id, ref),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE timeline_sources (
    source_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    source_label TEXT NOT NULL,
    source_ref TEXT,
    account_text TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, source_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, event_id) REFERENCES timeline_events(case_id, event_id) ON DELETE RESTRICT
);

CREATE TABLE analysis_runs (
    analysis_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    gate_status TEXT NOT NULL,
    selected_categories_json TEXT NOT NULL DEFAULT '[]',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (case_id, analysis_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE analysis_findings (
    finding_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    analysis_id TEXT NOT NULL,
    engine TEXT NOT NULL,
    category_or_rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    summary TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    reasoning TEXT NOT NULL,
    suggested_action TEXT,
    validator_status TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, finding_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, analysis_id) REFERENCES analysis_runs(case_id, analysis_id) ON DELETE RESTRICT
);
"""

_MIGRATION_002_SQL = """
CREATE TABLE evidence_events (
    event_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, evidence_id) REFERENCES evidence(case_id, evidence_id) ON DELETE RESTRICT
);

CREATE INDEX idx_evidence_events_case_ev_created
    ON evidence_events (case_id, evidence_id, created_at);
"""

_MIGRATION_003_SQL = """
CREATE TABLE spatial_planes (
    case_id TEXT NOT NULL,
    plane_id TEXT NOT NULL,
    name TEXT NOT NULL,
    surface_type TEXT NOT NULL,
    room TEXT,
    description TEXT,
    current_revision_id TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (case_id, plane_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_plane_revisions (
    case_id TEXT NOT NULL,
    plane_revision_id TEXT NOT NULL,
    plane_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
    calibration_state TEXT NOT NULL CHECK (calibration_state IN ('uncalibrated', 'rectified_unscaled', 'metric_calibrated')),
    width_m REAL,
    length_m REAL,
    aspect_ratio REAL,
    unit TEXT NOT NULL CHECK (unit IN ('meters', 'relative')),
    origin_description TEXT,
    axes_description TEXT,
    assumptions_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK (status IN ('draft', 'confirmed', 'superseded')),
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, plane_revision_id),
    UNIQUE (case_id, plane_id, revision_number),
    FOREIGN KEY (case_id, plane_id) REFERENCES spatial_planes(case_id, plane_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_calibrations (
    case_id TEXT NOT NULL,
    calibration_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    plane_id TEXT NOT NULL,
    current_revision_id TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (case_id, calibration_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, plane_id) REFERENCES spatial_planes(case_id, plane_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_calibration_revisions (
    case_id TEXT NOT NULL,
    calibration_revision_id TEXT NOT NULL,
    calibration_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
    photo_id TEXT NOT NULL,
    photo_sha256 TEXT NOT NULL,
    plane_revision_id TEXT NOT NULL,
    method TEXT NOT NULL CHECK (method IN ('four_point', 'multipoint')),
    calibration_state TEXT NOT NULL CHECK (calibration_state IN ('uncalibrated', 'rectified_unscaled', 'metric_calibrated')),
    h_img_to_plane_json TEXT NOT NULL,
    h_plane_to_img_json TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    quality_state TEXT NOT NULL CHECK (quality_state IN ('invalid', 'unverified', 'warning', 'checkpoint_verified')),
    confirmation_status TEXT NOT NULL CHECK (confirmation_status IN ('draft', 'confirmed', 'superseded')),
    confirmed_by TEXT,
    confirmed_at TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, calibration_revision_id),
    UNIQUE (case_id, calibration_id, revision_number),
    FOREIGN KEY (case_id, calibration_id) REFERENCES spatial_calibrations(case_id, calibration_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, plane_revision_id) REFERENCES spatial_plane_revisions(case_id, plane_revision_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_control_points (
    case_id TEXT NOT NULL,
    control_point_id TEXT NOT NULL,
    calibration_revision_id TEXT NOT NULL,
    point_index INTEGER NOT NULL CHECK (point_index >= 0),
    label TEXT NOT NULL,
    image_u REAL NOT NULL,
    image_v REAL NOT NULL,
    plane_x REAL NOT NULL,
    plane_y REAL NOT NULL,
    unit TEXT NOT NULL CHECK (unit IN ('meters', 'relative')),
    PRIMARY KEY (case_id, control_point_id),
    FOREIGN KEY (case_id, calibration_revision_id) REFERENCES spatial_calibration_revisions(case_id, calibration_revision_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_checkpoints (
    case_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    calibration_revision_id TEXT NOT NULL,
    label TEXT NOT NULL,
    image_u REAL NOT NULL,
    image_v REAL NOT NULL,
    plane_x REAL NOT NULL,
    plane_y REAL NOT NULL,
    unit TEXT NOT NULL CHECK (unit IN ('meters', 'relative')),
    residual_error REAL NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, checkpoint_id),
    FOREIGN KEY (case_id, calibration_revision_id) REFERENCES spatial_calibration_revisions(case_id, calibration_revision_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_positions (
    case_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    calibration_id TEXT NOT NULL,
    current_revision_id TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (case_id, position_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, evidence_id) REFERENCES evidence(case_id, evidence_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, calibration_id) REFERENCES spatial_calibrations(case_id, calibration_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_position_revisions (
    case_id TEXT NOT NULL,
    position_revision_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
    evidence_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    plane_revision_id TEXT NOT NULL,
    calibration_revision_id TEXT NOT NULL,
    det_ref TEXT,
    image_u REAL NOT NULL,
    image_v REAL NOT NULL,
    plane_x REAL NOT NULL,
    plane_y REAL NOT NULL,
    unit TEXT NOT NULL CHECK (unit IN ('meters', 'relative')),
    positioning_method TEXT NOT NULL CHECK (positioning_method IN ('manual', 'mask_centroid', 'contact_point')),
    plane_membership_confirmed INTEGER NOT NULL CHECK (plane_membership_confirmed IN (0, 1)),
    off_plane_flag INTEGER NOT NULL CHECK (off_plane_flag IN (0, 1)),
    in_supported_region INTEGER NOT NULL CHECK (in_supported_region IN (0, 1)),
    confirmation_status TEXT NOT NULL CHECK (confirmation_status IN ('draft', 'confirmed', 'superseded')),
    uncertainty_assumptions_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT,
    confirmed_by TEXT,
    confirmed_at TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, position_revision_id),
    UNIQUE (case_id, position_id, revision_number),
    FOREIGN KEY (case_id, position_id) REFERENCES spatial_positions(case_id, position_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, evidence_id) REFERENCES evidence(case_id, evidence_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, photo_id) REFERENCES photos(case_id, photo_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, plane_revision_id) REFERENCES spatial_plane_revisions(case_id, plane_revision_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, calibration_revision_id) REFERENCES spatial_calibration_revisions(case_id, calibration_revision_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_measurements (
    case_id TEXT NOT NULL,
    measurement_id TEXT NOT NULL,
    measurement_type TEXT NOT NULL,
    plane_revision_id TEXT NOT NULL,
    source_position_revisions_json TEXT NOT NULL,
    nominal_value REAL NOT NULL,
    unit TEXT NOT NULL CHECK (unit IN ('meters', 'relative')),
    uncertainty_json TEXT NOT NULL DEFAULT '{}',
    provenance_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, measurement_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, plane_revision_id) REFERENCES spatial_plane_revisions(case_id, plane_revision_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_assets (
    case_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK (asset_type IN ('rectified', 'overlay', 'export')),
    source_photo_id TEXT,
    calibration_revision_id TEXT,
    position_revision_id TEXT,
    relpath TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    params_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, asset_id),
    UNIQUE (case_id, relpath),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE spatial_export_selections (
    case_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    plane_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    position_revision_id TEXT NOT NULL,
    selected_by TEXT NOT NULL,
    selected_at TEXT NOT NULL,
    PRIMARY KEY (case_id, evidence_id),
    FOREIGN KEY (case_id, evidence_id) REFERENCES evidence(case_id, evidence_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, plane_id) REFERENCES spatial_planes(case_id, plane_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, position_id) REFERENCES spatial_positions(case_id, position_id) ON DELETE RESTRICT,
    FOREIGN KEY (case_id, position_revision_id) REFERENCES spatial_position_revisions(case_id, position_revision_id) ON DELETE RESTRICT
);

CREATE INDEX idx_spatial_cal_revs_cal ON spatial_calibration_revisions (case_id, calibration_id, revision_number);
CREATE INDEX idx_spatial_pos_revs_pos ON spatial_position_revisions (case_id, position_id, revision_number);
CREATE INDEX idx_spatial_assets_type ON spatial_assets (case_id, asset_type);
"""

_MIGRATION_004_SQL = """
CREATE TABLE reports (
    case_id TEXT NOT NULL,
    report_id TEXT NOT NULL,
    title TEXT NOT NULL,
    current_revision_id TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (case_id, report_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE RESTRICT
);

CREATE TABLE report_revisions (
    case_id TEXT NOT NULL,
    report_revision_id TEXT NOT NULL,
    report_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK(revision_number >= 1),
    template_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    source_fingerprint_sha256 TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    page_count INTEGER NOT NULL CHECK(page_count >= 1),
    pdf_relpath TEXT NOT NULL,
    pdf_sha256 TEXT NOT NULL,
    pdf_size_bytes INTEGER NOT NULL CHECK(pdf_size_bytes > 0),
    render_ms REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('completed', 'failed')),
    error_message TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, report_revision_id),
    UNIQUE(case_id, report_id, revision_number),
    UNIQUE(case_id, pdf_relpath),
    FOREIGN KEY (case_id, report_id) REFERENCES reports(case_id, report_id) ON DELETE RESTRICT
);

CREATE INDEX idx_report_revisions_report ON report_revisions (case_id, report_id, revision_number);
"""

CORE_MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="001_initial_schema",
        sql=_MIGRATION_001_SQL,
    ),
    Migration(
        version=2,
        name="002_evidence_events",
        sql=_MIGRATION_002_SQL,
    ),
    Migration(
        version=3,
        name="003_spatial_mapping",
        sql=_MIGRATION_003_SQL,
    ),
    Migration(
        version=4,
        name="004_report_generation",
        sql=_MIGRATION_004_SQL,
    ),
)
