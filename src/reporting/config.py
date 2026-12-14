"""Configuration contracts for Module 6 forensic PDF report generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.reporting.exceptions import ReportConfigurationError

SUPPORTED_PAGE_SIZES = ("A4", "LETTER")


@dataclass(frozen=True)
class ReportConfig:
    """Validated configuration controlling report sections, appendices, and layout."""

    include_executive_summary: bool = True
    include_notes_section: bool = True
    include_original_notes_appendix: bool = True
    include_confirmed_context_section: bool = True
    include_evidence_section: bool = True
    include_visual_figures: bool = True
    include_timeline_section: bool = True
    include_spatial_section: bool = True
    include_analytical_section: bool = True
    include_disclosures_section: bool = True
    include_historical_analyses: bool = False
    include_unreviewed_detections_appendix: bool = False
    selected_analysis_ids: tuple[str, ...] = ()
    detail_card_threshold: int = 8
    max_figure_width_px: int = 1200
    page_size: Literal["A4", "LETTER"] = "A4"
    max_image_dpi: int = 150
    template_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.page_size not in SUPPORTED_PAGE_SIZES:
            raise ReportConfigurationError(
                f"page_size must be one of {SUPPORTED_PAGE_SIZES}, got {self.page_size!r}."
            )
        if isinstance(self.max_image_dpi, bool) or not isinstance(self.max_image_dpi, int) or not (72 <= self.max_image_dpi <= 600):
            raise ReportConfigurationError(
                f"max_image_dpi must be an integer in [72, 600], got {self.max_image_dpi!r}."
            )
        if isinstance(self.detail_card_threshold, bool) or not isinstance(self.detail_card_threshold, int) or self.detail_card_threshold < 0:
            raise ReportConfigurationError(
                f"detail_card_threshold must be an integer >= 0, got {self.detail_card_threshold!r}."
            )
        if isinstance(self.max_figure_width_px, bool) or not isinstance(self.max_figure_width_px, int) or not (200 <= self.max_figure_width_px <= 4000):
            raise ReportConfigurationError(
                f"max_figure_width_px must be an integer in [200, 4000], got {self.max_figure_width_px!r}."
            )
        if not self.template_version or not self.template_version.strip():
            raise ReportConfigurationError("template_version must be non-empty.")

        # Mandatory governance safeguard: disclosures & limitations cannot be stripped
        # when spatial measurements or analytical findings are included.
        if (self.include_spatial_section or self.include_analytical_section) and not self.include_disclosures_section:
            raise ReportConfigurationError(
                "include_disclosures_section cannot be False when spatial or analytical sections are enabled."
            )
