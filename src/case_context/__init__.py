"""Phase C2 & C3 Case Context Knowledge Management & Extraction package."""

from typing import TYPE_CHECKING, Any

from src.case_context.exceptions import (
    ArchivedCaseError,
    CaseContextError,
    PromptBuildValidationError,
    ReferenceResolutionError,
    RevisionNotFoundError,
    TokenBudgetExceededError,
    ValidationError,
)
from src.case_context.extraction_models import (
    CANDIDATE_REVIEW_STATUSES,
    EXTRACTION_RUN_STATUSES,
    ExtractionCandidate,
    ExtractionConfig,
    ExtractionRun,
    ExtractionRunResult,
    ExtractionValidationSummary,
    TemporalExtraction,
)
from src.case_context.extraction_service import ContextExtractionService
from src.case_context.extraction_validator import (
    MAX_EXTRACTION_CANDIDATES,
    ExtractionSchemaError,
    build_extraction_payload,
    validate_extraction_response,
)
from src.case_context.extractor import (
    BackendExtractionResponse,
    ContextExtractorBackend,
    GroqExtractionClient,
    StubExtractionBackend,
)
from src.case_context.models import (
    CASE_STATUSES,
    CONTEXT_CATEGORIES,
    CONTEXT_ORIGINS,
    CONTEXT_STATUSES,
    NOTE_TYPES,
    REFERENCE_TARGET_TYPES,
    TEMPORAL_PRECISIONS,
    CaseOverview,
    CaseRecord,
    ContextRecord,
    ContextReference,
    NoteRecord,
    NoteRevision,
)
from src.case_context.service import CaseContextService

if TYPE_CHECKING:
    from src.case_context.__main__ import CLIActionResult, InvestigationCLI
    from src.case_context.evaluation import (
        DEFAULT_EVAL_FIXTURES_PATH,
        FixtureEvaluationResult,
        SuiteEvaluationReport,
        build_reference_stub_backend,
        evaluate_extraction_suite,
        format_evaluation_markdown,
        load_evaluation_fixtures,
        score_fixture_output,
    )
    from src.case_context.analysis_service import (
        CaseAnalysisService,
        PersistedAnalysisRun,
        PersistedFinding,
    )
    from src.case_context.prompt_builder import (
        BuiltCaseContext,
        CaseContextPromptBuilder,
        estimate_tokens,
    )
    from src.case_context.yolo_bridge import (
        LegacyImportResult,
        VisualAssociationResult,
        VisualPersistenceBridge,
    )
    from src.case_context.yolo_store import SQLiteYoloStore


_LAZY_EXPORTS = {
    "SQLiteYoloStore": "src.case_context.yolo_store",
    "VisualPersistenceBridge": "src.case_context.yolo_bridge",
    "LegacyImportResult": "src.case_context.yolo_bridge",
    "VisualAssociationResult": "src.case_context.yolo_bridge",
    "BuiltCaseContext": "src.case_context.prompt_builder",
    "CaseContextPromptBuilder": "src.case_context.prompt_builder",
    "estimate_tokens": "src.case_context.prompt_builder",
    "PersistedFinding": "src.case_context.analysis_service",
    "PersistedAnalysisRun": "src.case_context.analysis_service",
    "CaseAnalysisService": "src.case_context.analysis_service",
    "CLIActionResult": "src.case_context.__main__",
    "InvestigationCLI": "src.case_context.__main__",
    "DEFAULT_EVAL_FIXTURES_PATH": "src.case_context.evaluation",
    "FixtureEvaluationResult": "src.case_context.evaluation",
    "SuiteEvaluationReport": "src.case_context.evaluation",
    "build_reference_stub_backend": "src.case_context.evaluation",
    "evaluate_extraction_suite": "src.case_context.evaluation",
    "format_evaluation_markdown": "src.case_context.evaluation",
    "load_evaluation_fixtures": "src.case_context.evaluation",
    "score_fixture_output": "src.case_context.evaluation",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CASE_STATUSES",
    "NOTE_TYPES",
    "CONTEXT_CATEGORIES",
    "TEMPORAL_PRECISIONS",
    "CONTEXT_ORIGINS",
    "CONTEXT_STATUSES",
    "REFERENCE_TARGET_TYPES",
    "EXTRACTION_RUN_STATUSES",
    "CANDIDATE_REVIEW_STATUSES",
    "MAX_EXTRACTION_CANDIDATES",
    "CaseContextError",
    "ValidationError",
    "ArchivedCaseError",
    "ReferenceResolutionError",
    "RevisionNotFoundError",
    "ExtractionSchemaError",
    "CaseRecord",
    "NoteRevision",
    "NoteRecord",
    "ContextReference",
    "ContextRecord",
    "CaseOverview",
    "CaseContextService",
    "ExtractionConfig",
    "TemporalExtraction",
    "ExtractionCandidate",
    "ExtractionRun",
    "ExtractionValidationSummary",
    "ExtractionRunResult",
    "BackendExtractionResponse",
    "ContextExtractorBackend",
    "StubExtractionBackend",
    "GroqExtractionClient",
    "ContextExtractionService",
    "build_extraction_payload",
    "validate_extraction_response",
    "SQLiteYoloStore",
    "VisualPersistenceBridge",
    "LegacyImportResult",
    "VisualAssociationResult",
    "PromptBuildValidationError",
    "TokenBudgetExceededError",
    "BuiltCaseContext",
    "CaseContextPromptBuilder",
    "estimate_tokens",
    "PersistedFinding",
    "PersistedAnalysisRun",
    "CaseAnalysisService",
    "CLIActionResult",
    "InvestigationCLI",
    "DEFAULT_EVAL_FIXTURES_PATH",
    "FixtureEvaluationResult",
    "SuiteEvaluationReport",
    "build_reference_stub_backend",
    "evaluate_extraction_suite",
    "format_evaluation_markdown",
    "load_evaluation_fixtures",
    "score_fixture_output",
]
