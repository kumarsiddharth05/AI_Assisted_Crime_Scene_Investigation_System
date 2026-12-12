"""Domain models for Module 3 Phase S3 spatial persistence and revision tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DependencyStatus:
    """Read-time dependency staleness result (zero mutable stale flags)."""

    is_current: bool
    stale_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"is_current": self.is_current, "stale_reasons": list(self.stale_reasons)}


@dataclass(frozen=True)
class SpatialPlaneRecord:
    case_id: str
    plane_id: str
    name: str
    surface_type: str
    room: str | None
    description: str | None
    current_revision_id: str | None
    created_by: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialPlaneRevision:
    case_id: str
    plane_revision_id: str
    plane_id: str
    revision_number: int
    calibration_state: str
    width_m: float | None
    length_m: float | None
    aspect_ratio: float | None
    unit: str
    origin_description: str | None
    axes_description: str | None
    assumptions: dict[str, Any]
    status: str
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialCalibrationRecord:
    case_id: str
    calibration_id: str
    photo_id: str
    plane_id: str
    current_revision_id: str | None
    created_by: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialCalibrationRevision:
    case_id: str
    calibration_revision_id: str
    calibration_id: str
    revision_number: int
    photo_id: str
    photo_sha256: str
    plane_revision_id: str
    method: str
    calibration_state: str
    h_img_to_plane: list[list[float]]
    h_plane_to_img: list[list[float]]
    diagnostics: dict[str, Any]
    quality_state: str
    confirmation_status: str
    confirmed_by: str | None
    confirmed_at: str | None
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialControlPointRecord:
    case_id: str
    control_point_id: str
    calibration_revision_id: str
    point_index: int
    label: str
    image_u: float
    image_v: float
    plane_x: float
    plane_y: float
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialCheckpointRecord:
    case_id: str
    checkpoint_id: str
    calibration_revision_id: str
    label: str
    image_u: float
    image_v: float
    plane_x: float
    plane_y: float
    unit: str
    residual_error: float
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialPositionRecord:
    case_id: str
    position_id: str
    evidence_id: str
    photo_id: str
    calibration_id: str
    current_revision_id: str | None
    created_by: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialPositionRevision:
    case_id: str
    position_revision_id: str
    position_id: str
    revision_number: int
    evidence_id: str
    photo_id: str
    plane_revision_id: str
    calibration_revision_id: str
    det_ref: str | None
    image_u: float
    image_v: float
    plane_x: float
    plane_y: float
    unit: str
    positioning_method: str
    plane_membership_confirmed: bool
    off_plane_flag: bool
    in_supported_region: bool
    confirmation_status: str
    uncertainty_assumptions: dict[str, Any]
    notes: str | None
    confirmed_by: str | None
    confirmed_at: str | None
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialMeasurementRecord:
    case_id: str
    measurement_id: str
    measurement_type: str
    plane_revision_id: str
    source_position_revisions: tuple[str, ...]
    nominal_value: float
    unit: str
    uncertainty: dict[str, Any]
    provenance: dict[str, Any]
    created_by: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_position_revisions"] = list(self.source_position_revisions)
        return data


@dataclass(frozen=True)
class SpatialAssetRecord:
    case_id: str
    asset_id: str
    asset_type: str
    source_photo_id: str | None
    calibration_revision_id: str | None
    position_revision_id: str | None
    relpath: str
    sha256: str
    size_bytes: int
    params: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialExportSelection:
    case_id: str
    evidence_id: str
    plane_id: str
    position_id: str
    position_revision_id: str
    selected_by: str
    selected_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialIntegrityDiagnostics:
    case_id: str
    ok: bool
    checked_assets: int
    missing_assets: tuple[str, ...]
    corrupted_assets: tuple[str, ...]
    orphan_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "ok": self.ok,
            "checked_assets": self.checked_assets,
            "missing_assets": list(self.missing_assets),
            "corrupted_assets": list(self.corrupted_assets),
            "orphan_files": list(self.orphan_files),
        }
