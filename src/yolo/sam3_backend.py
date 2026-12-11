"""Decoupled SAM 3 inference request/response contract and SHA-256 mask storage (Stage V6).

Strictly CPU-isolated: pure Python stdlib + NumPy only (never imports torch or transformers).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

import httpx
import numpy as np

from src.yolo.exceptions import DetectorError, IntegrityError
from src.yolo.postprocess import (
    ExclusionRegion,
    PostProcessConfig,
    RawSAM3Prediction,
    postprocess_predictions,
)
from src.yolo.vocabulary import ForensicVocabulary

JOB_STATUSES = ("pending", "running", "completed", "interrupted", "failed")
_HF_TOKEN_REGEX = re.compile(r"hf_[A-Za-z0-9]{10,}")


def _sanitize_error_text(text: str, extra_secret: str | None = None) -> str:
    """Strip any Hugging Face or Roboflow API secrets from error strings."""
    cleaned = _HF_TOKEN_REGEX.sub("[REDACTED_HF_TOKEN]", text)
    for env_key in ("HF_TOKEN", "ROBOFLOW_API_KEY"):
        val = os.environ.get(env_key, "")
        if len(val) >= 6:
            cleaned = cleaned.replace(val, f"[REDACTED_{env_key}]")
    if extra_secret and len(extra_secret) >= 6:
        cleaned = cleaned.replace(extra_secret, "[REDACTED_ROBOFLOW_API_KEY]")
    return cleaned


def _assert_no_secret_leak(serialized_text: str) -> None:
    """V6-07 / R1: Block accidental HF_TOKEN or ROBOFLOW_API_KEY persistence in JSON artifacts."""
    if _HF_TOKEN_REGEX.search(serialized_text):
        raise IntegrityError("Secret-leak guard triggered: Hugging Face token pattern found in payload")
    for env_key in ("HF_TOKEN", "ROBOFLOW_API_KEY"):
        env_tok = os.environ.get(env_key, "")
        if len(env_tok) >= 8 and env_tok in serialized_text:
            raise IntegrityError(f"Secret-leak guard triggered: {env_key} environment value found in payload")


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    _assert_no_secret_leak(serialized)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _validate_safe_mask_relpath(rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise IntegrityError("Mask relative_path must be a non-empty string")
    if "\0" in rel_path or "\\" in rel_path or ":" in rel_path or rel_path.startswith("/"):
        raise IntegrityError(f"Unsafe mask relative_path: '{rel_path}'")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts or len(p.parts) < 2 or p.parts[0] != "masks":
        raise IntegrityError(f"Mask relative_path must stay inside 'masks/': '{rel_path}'")
    return p


@dataclass(frozen=True)
class SAM3ModelProvenance:
    model_id: str = "facebook/sam3"
    checkpoint_revision: str = "unknown"
    transformers_version: str = "unknown"
    torch_version: str = "unknown"
    precision: Literal["fp16", "fp32", "bf16"] = "fp16"
    attention_impl: str = "sdpa"
    device: str = "cpu"
    hardware_name: str = "unknown"
    embedding_reuse_used: bool = False
    vocabulary_version: str = "1.0.0"
    vocabulary_sha256: str = ""
    postprocess_version: str = "1.0.0"
    postprocess_sha256: str = ""
    batch_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SAM3ModelProvenance:
        return cls(**data)


@dataclass(frozen=True)
class MaskArtifact:
    mask_id: str
    raw_id: str
    relative_path: str
    sha256: str
    width: int
    height: int
    area_pixels: int
    mask_format: Literal["npz"] = "npz"

    def __post_init__(self) -> None:
        if not self.mask_id.strip():
            raise IntegrityError("MaskArtifact.mask_id must be non-empty")
        if not self.raw_id.strip():
            raise IntegrityError("MaskArtifact.raw_id must be non-empty")
        _validate_safe_mask_relpath(self.relative_path)
        if len(self.sha256) != 64 or not all(c in "0123456789abcdefABCDEF" for c in self.sha256):
            raise IntegrityError(f"MaskArtifact.sha256 must be 64-char hex, got '{self.sha256}'")
        if self.width <= 0 or self.height <= 0:
            raise IntegrityError(f"MaskArtifact dimensions must be positive, got {self.width}x{self.height}")
        if self.area_pixels < 0:
            raise IntegrityError(f"MaskArtifact.area_pixels must be >= 0, got {self.area_pixels}")
        if self.mask_format != "npz":
            raise IntegrityError(f"Unsupported mask_format '{self.mask_format}'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskArtifact:
        return cls(**data)


def save_mask_artifact(
    mask: np.ndarray,
    package_dir: Path,
    raw_id: str,
    mask_id: str,
) -> MaskArtifact:
    """Atomically save a 2D boolean mask as compressed .npz and return its SHA-256 MaskArtifact."""
    if mask.ndim != 2:
        raise IntegrityError(f"Mask must be 2D, got shape {mask.shape}")
    height, width = int(mask.shape[0]), int(mask.shape[1])
    if height <= 0 or width <= 0:
        raise IntegrityError(f"Mask dimensions must be positive, got {width}x{height}")

    mask_bool = np.asarray(mask, dtype=bool)
    area_pixels = int(np.count_nonzero(mask_bool))
    rel_path = f"masks/{mask_id}.npz"
    _validate_safe_mask_relpath(rel_path)

    masks_dir = package_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    target_path = masks_dir / f"{mask_id}.npz"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npz",
            dir=masks_dir,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            np.savez_compressed(f, mask=mask_bool.astype(np.uint8))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    sha256 = hashlib.sha256(target_path.read_bytes()).hexdigest()
    return MaskArtifact(
        mask_id=mask_id,
        raw_id=raw_id,
        relative_path=rel_path,
        sha256=sha256,
        width=width,
        height=height,
        area_pixels=area_pixels,
        mask_format="npz",
    )


def load_mask_artifact(
    artifact: MaskArtifact,
    package_dir: Path,
    *,
    verify_sha256: bool = True,
) -> np.ndarray:
    """Load and verify a MaskArtifact from `package_dir`, raising IntegrityError on tampering."""
    rel = _validate_safe_mask_relpath(artifact.relative_path)
    masks_root = (package_dir / "masks").resolve()
    target_path = (package_dir / rel).resolve()
    try:
        target_path.relative_to(masks_root)
    except ValueError as exc:
        raise IntegrityError(f"Path traversal outside masks/ directory: '{artifact.relative_path}'") from exc

    if not target_path.is_file():
        raise IntegrityError(f"Missing mask artifact file: {target_path}")

    raw_bytes = target_path.read_bytes()
    if verify_sha256:
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != artifact.sha256.lower():
            raise IntegrityError(
                f"SHA-256 mismatch for mask '{artifact.mask_id}': expected {artifact.sha256}, got {actual_sha}"
            )

    try:
        with np.load(target_path) as npz:
            arr = np.asarray(npz["mask"], dtype=bool)
    except Exception as exc:
        raise IntegrityError(f"Corrupted mask archive '{artifact.mask_id}': {exc}") from exc

    if arr.shape != (artifact.height, artifact.width):
        raise IntegrityError(
            f"Mask shape mismatch for '{artifact.mask_id}': expected {(artifact.height, artifact.width)}, got {arr.shape}"
        )
    return arr


@dataclass(frozen=True)
class SAM3InferenceRequest:
    request_id: str
    case_id: str
    photo_id: str
    photo_sha256: str
    image_relative_path: str
    image_width: int
    image_height: int
    model_id: str
    vocabulary_version: str
    vocabulary_sha256: str
    selected_concepts: list[dict[str, Any]]
    postprocess_config: dict[str, Any]
    exclusion_regions: list[dict[str, Any]]
    created_at: str
    request_sha256: str
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SAM3InferenceRequest:
        return cls(**data)


def build_inference_request(
    *,
    request_id: str,
    case_id: str,
    photo_id: str,
    photo_sha256: str,
    image_relative_path: str,
    image_width: int,
    image_height: int,
    vocabulary: ForensicVocabulary,
    postprocess_config: PostProcessConfig | None = None,
    include_contextual: bool = False,
    categories: list[str] | None = None,
    priorities: list[str] | None = None,
    model_id: str = "facebook/sam3",
) -> SAM3InferenceRequest:
    """Build a deterministic SAM3InferenceRequest from ForensicVocabulary and PostProcessConfig."""
    pp_cfg = postprocess_config or PostProcessConfig()
    concepts = vocabulary.active_concepts(
        include_contextual=include_contextual,
        categories=categories,
        priorities=priorities,
    )
    concept_dicts = [c.to_dict() for c in concepts]
    pp_dict = pp_cfg.to_dict()
    excl_dicts = [r.to_dict() for r in pp_cfg.exclusion_regions]

    canonical_body = {
        "schema_version": "1.0",
        "request_id": request_id,
        "case_id": case_id,
        "photo_id": photo_id,
        "photo_sha256": photo_sha256,
        "image_relative_path": image_relative_path,
        "image_width": image_width,
        "image_height": image_height,
        "model_id": model_id,
        "vocabulary_version": vocabulary.configuration_version,
        "vocabulary_sha256": vocabulary.config_sha256(),
        "selected_concepts": concept_dicts,
        "postprocess_config": pp_dict,
        "exclusion_regions": excl_dicts,
    }
    req_sha = hashlib.sha256(
        json.dumps(canonical_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return SAM3InferenceRequest(
        schema_version="1.0",
        request_id=request_id,
        case_id=case_id,
        photo_id=photo_id,
        photo_sha256=photo_sha256,
        image_relative_path=image_relative_path,
        image_width=image_width,
        image_height=image_height,
        model_id=model_id,
        vocabulary_version=vocabulary.configuration_version,
        vocabulary_sha256=vocabulary.config_sha256(),
        selected_concepts=concept_dicts,
        postprocess_config=pp_dict,
        exclusion_regions=excl_dicts,
        created_at=datetime.now(timezone.utc).isoformat(),
        request_sha256=req_sha,
    )


@dataclass(frozen=True)
class SAM3InferenceResponse:
    request_id: str
    case_id: str
    photo_id: str
    photo_sha256: str
    status: Literal["pending", "running", "completed", "interrupted", "failed"]
    provenance: SAM3ModelProvenance
    raw_predictions: list[dict[str, Any]] = field(default_factory=list)
    processed_retained: list[dict[str, Any]] = field(default_factory=list)
    processed_suppressed: list[dict[str, Any]] = field(default_factory=list)
    masks: list[MaskArtifact] = field(default_factory=list)
    inference_duration_ms: float | None = None
    peak_gpu_memory_mb: float | None = None
    errors: list[str] = field(default_factory=list)
    completed_at: str = ""
    resumable: bool = False
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.status not in JOB_STATUSES:
            raise IntegrityError(f"Invalid job status '{self.status}'; expected one of {JOB_STATUSES}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "case_id": self.case_id,
            "photo_id": self.photo_id,
            "photo_sha256": self.photo_sha256,
            "status": self.status,
            "provenance": self.provenance.to_dict(),
            "raw_predictions": self.raw_predictions,
            "processed_retained": self.processed_retained,
            "processed_suppressed": self.processed_suppressed,
            "masks": [m.to_dict() for m in self.masks],
            "inference_duration_ms": self.inference_duration_ms,
            "peak_gpu_memory_mb": self.peak_gpu_memory_mb,
            "errors": self.errors,
            "completed_at": self.completed_at,
            "resumable": self.resumable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SAM3InferenceResponse:
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            request_id=str(data["request_id"]),
            case_id=str(data["case_id"]),
            photo_id=str(data["photo_id"]),
            photo_sha256=str(data["photo_sha256"]),
            status=data["status"],
            provenance=SAM3ModelProvenance.from_dict(data["provenance"]),
            raw_predictions=list(data.get("raw_predictions", ())),
            processed_retained=list(data.get("processed_retained", ())),
            processed_suppressed=list(data.get("processed_suppressed", ())),
            masks=[MaskArtifact.from_dict(m) for m in data.get("masks", ())],
            inference_duration_ms=data.get("inference_duration_ms"),
            peak_gpu_memory_mb=data.get("peak_gpu_memory_mb"),
            errors=list(data.get("errors", ())),
            completed_at=str(data.get("completed_at", "")),
            resumable=bool(data.get("resumable", False)),
        )


def write_request_package(request: SAM3InferenceRequest, package_dir: Path) -> Path:
    out_path = package_dir / "request.json"
    _atomic_write_json(out_path, request.to_dict())
    return out_path


def load_request_package(package_dir: Path) -> SAM3InferenceRequest:
    req_path = package_dir / "request.json"
    if not req_path.is_file():
        raise IntegrityError(f"Request package file not found: {req_path}")
    return SAM3InferenceRequest.from_dict(json.loads(req_path.read_text(encoding="utf-8")))


def write_response_package(response: SAM3InferenceResponse, package_dir: Path) -> Path:
    out_path = package_dir / "response.json"
    _atomic_write_json(out_path, response.to_dict())
    return out_path


def load_response_package(package_dir: Path) -> SAM3InferenceResponse:
    resp_path = package_dir / "response.json"
    if not resp_path.is_file():
        raise IntegrityError(f"Response package file not found: {resp_path}")
    return SAM3InferenceResponse.from_dict(json.loads(resp_path.read_text(encoding="utf-8")))


def validate_response_package(
    package_dir: Path,
    *,
    expected_photo_sha256: str | None = None,
    expected_request_id: str | None = None,
    verify_masks: bool = True,
) -> SAM3InferenceResponse:
    """Validate response schema, photo/request identity, and all referenced MaskArtifacts."""
    resp = load_response_package(package_dir)
    if resp.schema_version != "1.0":
        raise IntegrityError(f"Unsupported response schema_version '{resp.schema_version}'")
    if expected_photo_sha256 is not None and resp.photo_sha256.lower() != expected_photo_sha256.lower():
        raise IntegrityError(
            f"Response photo_sha256 mismatch: expected {expected_photo_sha256}, got {resp.photo_sha256}"
        )
    if expected_request_id is not None and resp.request_id != expected_request_id:
        raise IntegrityError(
            f"Response request_id mismatch: expected {expected_request_id}, got {resp.request_id}"
        )

    if verify_masks:
        for artifact in resp.masks:
            load_mask_artifact(artifact, package_dir, verify_sha256=True)

    return resp


class SAM3WorkerBackend(Protocol):
    """Protocol for decoupled SAM 3 inference workers (offline stub or Colab GPU)."""

    def execute_request(
        self,
        request: SAM3InferenceRequest,
        image_path: Path,
        output_dir: Path,
    ) -> SAM3InferenceResponse: ...


def _postprocess_config_from_dict(data: dict[str, Any]) -> PostProcessConfig:
    excl = tuple(
        ExclusionRegion(
            region_id=str(r["region_id"]),
            bbox_xyxy=tuple(float(v) for v in r["bbox_xyxy"]),  # type: ignore[arg-type]
            reason=str(r["reason"]),
            overlap_threshold=float(r.get("overlap_threshold", 0.50)),
        )
        for r in data.get("exclusion_regions", ())
    )
    return PostProcessConfig(
        configuration_version=str(data.get("configuration_version", "1.0.0")),
        default_confidence_threshold=float(data.get("default_confidence_threshold", 0.25)),
        class_confidence_thresholds={k: float(v) for k, v in data.get("class_confidence_thresholds", {}).items()},
        box_iou_threshold=float(data.get("box_iou_threshold", 0.50)),
        mask_iou_threshold=float(data.get("mask_iou_threshold", 0.50)),
        min_mask_area_pixels=int(data.get("min_mask_area_pixels", 1)),
        max_mask_area_ratio=float(data.get("max_mask_area_ratio", 0.95)),
        min_mask_bbox_overlap=float(data.get("min_mask_bbox_overlap", 0.05)),
        exclusion_regions=excl,
    )


class StubSAM3Worker:
    """Deterministic offline SAM 3 worker for CPU testing and job-lifecycle simulation."""

    def __init__(
        self,
        vocabulary: ForensicVocabulary,
        *,
        simulate_status: Literal["completed", "interrupted", "failed"] = "completed",
        error_message: str | None = None,
    ) -> None:
        self.vocabulary = vocabulary
        self.simulate_status = simulate_status
        self.error_message = error_message

    def execute_request(
        self,
        request: SAM3InferenceRequest,
        image_path: Path,
        output_dir: Path,
    ) -> SAM3InferenceResponse:
        if not image_path.is_file():
            raise IntegrityError(f"Image file not found: {image_path}")
        actual_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if actual_sha != request.photo_sha256.lower():
            raise IntegrityError(
                f"Photo SHA-256 mismatch for '{request.photo_id}': expected {request.photo_sha256}, got {actual_sha}"
            )

        pp_cfg = _postprocess_config_from_dict(request.postprocess_config)
        provenance = SAM3ModelProvenance(
            model_id=request.model_id,
            checkpoint_revision="stub-rev-1.0",
            transformers_version="stub",
            torch_version="stub",
            precision="fp32",
            attention_impl="stub",
            device="cpu",
            hardware_name="offline-stub",
            embedding_reuse_used=False,
            vocabulary_version=request.vocabulary_version,
            vocabulary_sha256=request.vocabulary_sha256,
            postprocess_version=pp_cfg.configuration_version,
            postprocess_sha256=pp_cfg.config_sha256(),
        )

        if self.simulate_status in ("interrupted", "failed"):
            err = self.error_message or f"Simulated worker {self.simulate_status} state"
            resp = SAM3InferenceResponse(
                request_id=request.request_id,
                case_id=request.case_id,
                photo_id=request.photo_id,
                photo_sha256=request.photo_sha256,
                status=self.simulate_status,
                provenance=provenance,
                errors=[err],
                completed_at=datetime.now(timezone.utc).isoformat(),
                resumable=(self.simulate_status == "interrupted"),
            )
            write_response_package(resp, output_dir)
            return resp

        w, h = request.image_width, request.image_height
        raw_preds: list[RawSAM3Prediction] = []
        raw_dicts: list[dict[str, Any]] = []
        mask_artifacts: list[MaskArtifact] = []

        for idx, concept in enumerate(request.selected_concepts[:3], start=1):
            raw_id = f"raw_{idx:03d}"
            mask_id = f"mask_{idx:03d}"
            prompt = str(concept["prompts"][0])
            x1 = max(0, min(w - 2, int(w * (0.1 * idx))))
            y1 = max(0, min(h - 2, int(h * (0.1 * idx))))
            x2 = max(x1 + 2, min(w, x1 + max(4, w // 5)))
            y2 = max(y1 + 2, min(h, y1 + max(4, h // 5)))
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True

            artifact = save_mask_artifact(mask, output_dir, raw_id, mask_id)
            mask_artifacts.append(artifact)
            raw_preds.append(
                RawSAM3Prediction(
                    raw_id=raw_id,
                    photo_id=request.photo_id,
                    source_prompt=prompt,
                    confidence=0.80 - idx * 0.05,
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    image_width=w,
                    image_height=h,
                    mask=mask,
                    mask_ref=artifact.relative_path,
                )
            )
            raw_dicts.append(
                {
                    "raw_id": raw_id,
                    "photo_id": request.photo_id,
                    "source_prompt": prompt,
                    "confidence": 0.80 - idx * 0.05,
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "mask_ref": artifact.relative_path,
                }
            )

        pp_res = postprocess_predictions(raw_preds, self.vocabulary, pp_cfg)
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="completed",
            provenance=provenance,
            raw_predictions=raw_dicts,
            processed_retained=[asdict(p) for p in pp_res.retained],
            processed_suppressed=[asdict(p) for p in pp_res.suppressed],
            masks=mask_artifacts,
            inference_duration_ms=12.5,
            peak_gpu_memory_mb=0.0,
            errors=[],
            completed_at=datetime.now(timezone.utc).isoformat(),
            resumable=False,
        )
        write_response_package(resp, output_dir)
        return resp


def _decode_coco_leb128_counts(counts_str: str) -> list[int]:
    """Decode COCO LEB128 string-compressed RLE counts (matching pycocotools)."""
    if not counts_str:
        raise IntegrityError("Empty COCO RLE counts string")
    counts: list[int] = []
    p = 0
    n = len(counts_str)
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            if p >= n:
                raise IntegrityError("Truncated COCO RLE LEB128 stream")
            c = ord(counts_str[p]) - 48
            if c < 0 or c > 63:
                raise IntegrityError(f"Invalid COCO RLE character code at index {p}")
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -(1 << (5 * k))
        if len(counts) > 2:
            x += counts[-2]
        if x < 0:
            raise IntegrityError(f"Negative decoded COCO RLE run length: {x}")
        counts.append(x)
    return counts


def decode_coco_rle(
    rle: dict[str, Any],
    *,
    expected_height: int,
    expected_width: int,
) -> np.ndarray:
    """Pure-Python/NumPy COCO RLE decoder (supports LEB128 string and list[int] counts)."""
    if not isinstance(rle, dict):
        raise IntegrityError(f"RLE payload must be a dict, got {type(rle).__name__}")
    size = rle.get("size")
    if size != [expected_height, expected_width]:
        raise IntegrityError(
            f"RLE size mismatch: expected {[expected_height, expected_width]}, got {size!r}"
        )

    raw_counts = rle.get("counts")
    if isinstance(raw_counts, str):
        counts = _decode_coco_leb128_counts(raw_counts)
    elif isinstance(raw_counts, list):
        counts = [int(c) for c in raw_counts]
        if any(c < 0 for c in counts):
            raise IntegrityError("Uncompressed COCO RLE counts must be non-negative")
    else:
        raise IntegrityError(f"Unsupported COCO RLE counts type: {type(raw_counts).__name__}")

    total_pixels = expected_height * expected_width
    if sum(counts) != total_pixels:
        raise IntegrityError(
            f"Corrupted COCO RLE counts: sum={sum(counts)} != expected {total_pixels}"
        )

    flat = np.zeros(total_pixels, dtype=bool)
    pos = 0
    val = False
    for run in counts:
        if val and run > 0:
            flat[pos : pos + run] = True
        pos += run
        val = not val

    return flat.reshape((expected_height, expected_width), order="F")


def mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Derive tight display-oriented [x_min, y_min, x_max, y_max] bbox from a 2D boolean mask."""
    if mask.ndim != 2:
        raise DetectorError(f"Mask must be 2D for bbox derivation, got shape {mask.shape}")
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise DetectorError("Cannot derive bounding box from an empty segmentation mask")
    return (
        float(xs.min()),
        float(ys.min()),
        float(xs.max()) + 1.0,
        float(ys.max()) + 1.0,
    )


@dataclass(frozen=True)
class RoboflowConfig:
    """Configuration for Roboflow Serverless SAM 3 concept-segmentation endpoint."""

    endpoint: str = "https://serverless.roboflow.com/sam3/concept_segment"
    api_key: str | None = None
    max_batch_size: int = 16
    output_prob_thresh: float = 0.25
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise ValueError("RoboflowConfig.endpoint must be non-empty")
        if not (1 <= self.max_batch_size <= 16):
            raise ValueError(f"RoboflowConfig.max_batch_size must be in [1, 16], got {self.max_batch_size}")
        if not (0.0 < self.output_prob_thresh <= 1.0):
            raise ValueError(
                f"RoboflowConfig.output_prob_thresh must be in (0.0, 1.0], got {self.output_prob_thresh}"
            )
        if self.timeout_seconds <= 0.0:
            raise ValueError(f"RoboflowConfig.timeout_seconds must be > 0, got {self.timeout_seconds}")


class RoboflowSAM3Worker:
    """Primary SAM 3 worker calling Roboflow Serverless SAM 3 with <=16-concept batching & resume."""

    def __init__(
        self,
        vocabulary: ForensicVocabulary,
        *,
        config: RoboflowConfig | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.vocabulary = vocabulary
        self.config = config or RoboflowConfig()
        self._http_client = http_client

    def _resolve_api_key(self) -> str:
        key = self.config.api_key if self.config.api_key is not None else os.environ.get("ROBOFLOW_API_KEY", "")
        cleaned = key.strip()
        if not cleaned:
            raise DetectorError("ROBOFLOW_API_KEY is not configured")
        return cleaned

    def execute_request(
        self,
        request: SAM3InferenceRequest,
        image_path: Path,
        output_dir: Path,
    ) -> SAM3InferenceResponse:
        import base64
        import time

        api_key = self._resolve_api_key()

        if not image_path.is_file():
            raise IntegrityError(f"Image file not found: {image_path}")
        image_bytes = image_path.read_bytes()
        actual_sha = hashlib.sha256(image_bytes).hexdigest()
        if actual_sha != request.photo_sha256.lower():
            raise IntegrityError(
                f"Photo SHA-256 mismatch for '{request.photo_id}': expected {request.photo_sha256}, got {actual_sha}"
            )

        pp_cfg = _postprocess_config_from_dict(request.postprocess_config)
        prompts = [str(c["prompts"][0]) for c in request.selected_concepts]
        batches = [
            prompts[i : i + self.config.max_batch_size]
            for i in range(0, len(prompts), self.config.max_batch_size)
        ]

        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = output_dir / "batch_checkpoint.json"
        ckpt: dict[str, Any] = {
            "request_id": request.request_id,
            "photo_sha256": request.photo_sha256,
            "batches": {},
        }
        if ckpt_path.is_file():
            loaded_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                loaded_ckpt.get("request_id") == request.request_id
                and loaded_ckpt.get("photo_sha256") == request.photo_sha256
            ):
                ckpt = loaded_ckpt

        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        provenance = SAM3ModelProvenance(
            model_id="facebook/sam3",
            checkpoint_revision="roboflow-serverless-sam3",
            transformers_version="roboflow-api",
            torch_version="serverless",
            precision="fp16",
            attention_impl="serverless",
            device="roboflow_api",
            hardware_name="roboflow_serverless",
            embedding_reuse_used=False,
            vocabulary_version=request.vocabulary_version,
            vocabulary_sha256=request.vocabulary_sha256,
            postprocess_version=pp_cfg.configuration_version,
            postprocess_sha256=pp_cfg.config_sha256(),
            batch_count=len(batches),
        )

        def _interrupted_or_failed(
            status: Literal["interrupted", "failed"],
            err_msg: str,
            total_ms: float,
        ) -> SAM3InferenceResponse:
            safe_err = _sanitize_error_text(err_msg, extra_secret=api_key)
            resp = SAM3InferenceResponse(
                request_id=request.request_id,
                case_id=request.case_id,
                photo_id=request.photo_id,
                photo_sha256=request.photo_sha256,
                status=status,
                provenance=provenance,
                inference_duration_ms=round(total_ms, 2),
                peak_gpu_memory_mb=None,
                errors=[safe_err],
                completed_at=datetime.now(timezone.utc).isoformat(),
                resumable=(status == "interrupted"),
            )
            write_response_package(resp, output_dir)
            return resp

        own_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.config.timeout_seconds)
        t_total = time.perf_counter()
        all_prompt_results: list[dict[str, Any]] = []

        try:
            for idx, batch in enumerate(batches, start=1):
                b_key = str(idx)
                saved_batch = ckpt["batches"].get(b_key)
                if saved_batch is not None and saved_batch.get("prompts") == batch:
                    all_prompt_results.extend(saved_batch["prompt_results"])
                    continue

                payload = {
                    "image": {"type": "base64", "value": encoded_image},
                    "prompts": [{"type": "text", "text": p} for p in batch],
                    "output_prob_thresh": self.config.output_prob_thresh,
                    "format": "rle",
                }
                try:
                    http_resp = client.post(
                        self.config.endpoint,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                except httpx.TimeoutException as exc:
                    return _interrupted_or_failed(
                        "interrupted",
                        f"Batch {idx}/{len(batches)} timed out: {exc}",
                        (time.perf_counter() - t_total) * 1000.0,
                    )
                except httpx.HTTPError as exc:
                    return _interrupted_or_failed(
                        "interrupted",
                        f"Batch {idx}/{len(batches)} HTTP transport error: {exc}",
                        (time.perf_counter() - t_total) * 1000.0,
                    )

                if http_resp.status_code in (401, 403):
                    return _interrupted_or_failed(
                        "failed",
                        f"Roboflow authentication failed (HTTP {http_resp.status_code})",
                        (time.perf_counter() - t_total) * 1000.0,
                    )

                if http_resp.status_code == 429 or http_resp.status_code >= 500:
                    return _interrupted_or_failed(
                        "interrupted",
                        f"Batch {idx}/{len(batches)} transient HTTP {http_resp.status_code}",
                        (time.perf_counter() - t_total) * 1000.0,
                    )

                if http_resp.status_code != 200:
                    return _interrupted_or_failed(
                        "failed",
                        f"Batch {idx}/{len(batches)} HTTP {http_resp.status_code}: {http_resp.text[:200]}",
                        (time.perf_counter() - t_total) * 1000.0,
                    )

                try:
                    batch_json = http_resp.json()
                    prompt_results = batch_json["prompt_results"]
                    if not isinstance(prompt_results, list):
                        raise ValueError("prompt_results must be a list")
                except Exception as exc:
                    return _interrupted_or_failed(
                        "interrupted",
                        f"Batch {idx}/{len(batches)} malformed JSON response: {exc}",
                        (time.perf_counter() - t_total) * 1000.0,
                    )

                ckpt["batches"][b_key] = {
                    "prompts": batch,
                    "prompt_results": prompt_results,
                }
                _atomic_write_json(ckpt_path, ckpt)
                all_prompt_results.extend(prompt_results)
        finally:
            if own_client:
                client.close()

        raw_preds: list[RawSAM3Prediction] = []
        raw_dicts: list[dict[str, Any]] = []
        mask_artifacts: list[MaskArtifact] = []
        raw_counter = 1

        try:
            for group in all_prompt_results:
                prompt_text = str(group.get("echo", {}).get("text", "")).strip()
                for pred in group.get("predictions", []):
                    conf = float(pred["confidence"])
                    rle = pred["masks"]
                    mask_bool = decode_coco_rle(
                        rle,
                        expected_height=request.image_height,
                        expected_width=request.image_width,
                    )
                    bbox = mask_to_bbox_xyxy(mask_bool)
                    raw_id = f"raw_{raw_counter:03d}"
                    mask_id = f"mask_{raw_counter:03d}"
                    raw_counter += 1

                    artifact = save_mask_artifact(mask_bool, output_dir, raw_id, mask_id)
                    mask_artifacts.append(artifact)
                    raw_preds.append(
                        RawSAM3Prediction(
                            raw_id=raw_id,
                            photo_id=request.photo_id,
                            source_prompt=prompt_text,
                            confidence=conf,
                            bbox_xyxy=bbox,
                            image_width=request.image_width,
                            image_height=request.image_height,
                            mask=mask_bool,
                            mask_ref=artifact.relative_path,
                        )
                    )
                    raw_dicts.append(
                        {
                            "raw_id": raw_id,
                            "photo_id": request.photo_id,
                            "source_prompt": prompt_text,
                            "confidence": conf,
                            "bbox_xyxy": list(bbox),
                            "mask_ref": artifact.relative_path,
                        }
                    )
        except Exception as exc:
            return _interrupted_or_failed(
                "interrupted",
                f"Malformed RLE/prediction payload: {exc}",
                (time.perf_counter() - t_total) * 1000.0,
            )

        pp_res = postprocess_predictions(raw_preds, self.vocabulary, pp_cfg)
        resp = SAM3InferenceResponse(
            request_id=request.request_id,
            case_id=request.case_id,
            photo_id=request.photo_id,
            photo_sha256=request.photo_sha256,
            status="completed",
            provenance=provenance,
            raw_predictions=raw_dicts,
            processed_retained=[asdict(p) for p in pp_res.retained],
            processed_suppressed=[asdict(p) for p in pp_res.suppressed],
            masks=mask_artifacts,
            inference_duration_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
            peak_gpu_memory_mb=None,
            errors=[],
            completed_at=datetime.now(timezone.utc).isoformat(),
            resumable=False,
        )
        write_response_package(resp, output_dir)
        return resp
