"""Exception hierarchy for Phase C2 Case Context Knowledge Management."""

from __future__ import annotations


class CaseContextError(Exception):
    """Base exception for all Case Context operations."""


class ValidationError(CaseContextError):
    """Raised on invalid input fields, empty content, no-op edits, or ungrounded excerpts."""


class ArchivedCaseError(CaseContextError):
    """Raised when mutating a case or its records while the case is archived or closed."""


class ReferenceResolutionError(CaseContextError):
    """Raised when a target reference is missing, cross-case, self-referential, or invalid."""


class RevisionNotFoundError(CaseContextError):
    """Raised when a requested note revision number does not exist."""


class PromptBuildValidationError(CaseContextError):
    """Raised when built case_context fails Draft-07 schema, ref, or hygiene validation."""


class TokenBudgetExceededError(CaseContextError):
    """Raised when estimated case_context tokens exceed the configured budget."""

    def __init__(
        self,
        message: str,
        *,
        estimated_tokens: int,
        token_budget: int,
        section_breakdown: dict[str, int],
    ) -> None:
        super().__init__(message)
        self.estimated_tokens = estimated_tokens
        self.token_budget = token_budget
        self.section_breakdown = dict(section_breakdown)
