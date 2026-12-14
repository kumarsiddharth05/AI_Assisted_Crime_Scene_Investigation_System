"""Centralized restrained typography, palette, and TableStyle builders for Module 6."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import TableStyle

_FONTS_REGISTERED = False
_BASE_FONT = "Helvetica"
_BOLD_FONT = "Helvetica-Bold"
_ITALIC_FONT = "Helvetica-Oblique"

# Restrained forensic palette (no decorative seals or dramatic backgrounds)
PALETTE = {
    "ink": colors.HexColor("#0f172a"),
    "slate_dark": colors.HexColor("#1e293b"),
    "slate_muted": colors.HexColor("#475569"),
    "border": colors.HexColor("#cbd5e1"),
    "header_bg": colors.HexColor("#e2e8f0"),
    "zebra_bg": colors.HexColor("#f8fafc"),
    "banner_bg": colors.HexColor("#ffedd5"),
    "banner_ink": colors.HexColor("#7c2d12"),
    "warn_bg": colors.HexColor("#fef3c7"),
    "warn_ink": colors.HexColor("#92400e"),
    "alert_bg": colors.HexColor("#fee2e2"),
    "alert_ink": colors.HexColor("#991b1b"),
    "accent": colors.HexColor("#1d4ed8"),
}


def ensure_report_fonts() -> tuple[str, str, str]:
    """Register ReportLab bundled Vera TTF fonts with clean Helvetica fallback."""
    global _FONTS_REGISTERED, _BASE_FONT, _BOLD_FONT, _ITALIC_FONT
    if _FONTS_REGISTERED:
        return _BASE_FONT, _BOLD_FONT, _ITALIC_FONT

    fonts_dir = Path(reportlab.__file__).resolve().parent / "fonts"
    vera = fonts_dir / "Vera.ttf"
    vera_bd = fonts_dir / "VeraBd.ttf"
    vera_it = fonts_dir / "VeraIt.ttf"
    vera_bi = fonts_dir / "VeraBI.ttf"
    if vera.is_file() and vera_bd.is_file():
        try:
            pdfmetrics.registerFont(TTFont("Vera", str(vera)))
            pdfmetrics.registerFont(TTFont("VeraBd", str(vera_bd)))
            if vera_it.is_file():
                pdfmetrics.registerFont(TTFont("VeraIt", str(vera_it)))
            if vera_bi.is_file():
                pdfmetrics.registerFont(TTFont("VeraBI", str(vera_bi)))
            pdfmetrics.registerFontFamily(
                "Vera",
                normal="Vera",
                bold="VeraBd",
                italic="VeraIt" if vera_it.is_file() else "Vera",
                boldItalic="VeraBI" if vera_bi.is_file() else "VeraBd",
            )
            _BASE_FONT = "Vera"
            _BOLD_FONT = "VeraBd"
            _ITALIC_FONT = "VeraIt" if vera_it.is_file() else "Vera"
        except Exception:
            _BASE_FONT = "Helvetica"
            _BOLD_FONT = "Helvetica-Bold"
            _ITALIC_FONT = "Helvetica-Oblique"
    _FONTS_REGISTERED = True
    return _BASE_FONT, _BOLD_FONT, _ITALIC_FONT


def resolve_page_size(page_size: str) -> tuple[float, float]:
    return LETTER if page_size == "LETTER" else A4


@dataclass(frozen=True)
class ReportStyles:
    base_font: str
    bold_font: str
    italic_font: str
    margin_mm: float
    content_width_pt: float
    cover_title: ParagraphStyle
    cover_subtitle: ParagraphStyle
    h1: ParagraphStyle
    h2: ParagraphStyle
    h3: ParagraphStyle
    body: ParagraphStyle
    small: ParagraphStyle
    caption: ParagraphStyle
    banner: ParagraphStyle
    warn_banner: ParagraphStyle
    historical_banner: ParagraphStyle
    cell: ParagraphStyle
    cell_bold: ParagraphStyle


def build_report_styles(page_size: str = "A4") -> ReportStyles:
    base_font, bold_font, italic_font = ensure_report_fonts()
    ps = resolve_page_size(page_size)
    margin = 18.0
    content_w = float(ps[0]) - 2.0 * (margin * mm)
    base_ss = getSampleStyleSheet()

    return ReportStyles(
        base_font=base_font,
        bold_font=bold_font,
        italic_font=italic_font,
        margin_mm=margin,
        content_width_pt=content_w,
        cover_title=ParagraphStyle(
            "RPT_CoverTitle",
            parent=base_ss["Heading1"],
            fontName=bold_font,
            fontSize=20,
            leading=24,
            spaceAfter=8,
            textColor=PALETTE["ink"],
        ),
        cover_subtitle=ParagraphStyle(
            "RPT_CoverSubtitle",
            parent=base_ss["BodyText"],
            fontName=base_font,
            fontSize=11,
            leading=15,
            spaceAfter=6,
            textColor=PALETTE["slate_dark"],
        ),
        h1=ParagraphStyle(
            "RPT_H1",
            parent=base_ss["Heading1"],
            fontName=bold_font,
            fontSize=14,
            leading=18,
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True,
            textColor=PALETTE["ink"],
        ),
        h2=ParagraphStyle(
            "RPT_H2",
            parent=base_ss["Heading2"],
            fontName=bold_font,
            fontSize=11,
            leading=14,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
            textColor=PALETTE["slate_dark"],
        ),
        h3=ParagraphStyle(
            "RPT_H3",
            parent=base_ss["Heading3"],
            fontName=bold_font,
            fontSize=9.5,
            leading=12.5,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=True,
            textColor=PALETTE["slate_dark"],
        ),
        body=ParagraphStyle(
            "RPT_Body",
            parent=base_ss["BodyText"],
            fontName=base_font,
            fontSize=9.2,
            leading=13,
            spaceAfter=4,
            textColor=PALETTE["ink"],
        ),
        small=ParagraphStyle(
            "RPT_Small",
            parent=base_ss["BodyText"],
            fontName=base_font,
            fontSize=8.2,
            leading=11,
            spaceAfter=2,
            textColor=PALETTE["slate_muted"],
        ),
        caption=ParagraphStyle(
            "RPT_Caption",
            parent=base_ss["BodyText"],
            fontName=italic_font,
            fontSize=8.0,
            leading=10.5,
            spaceBefore=2,
            spaceAfter=6,
            textColor=PALETTE["slate_muted"],
        ),
        banner=ParagraphStyle(
            "RPT_Banner",
            parent=base_ss["BodyText"],
            fontName=bold_font,
            fontSize=9.5,
            leading=13,
            textColor=PALETTE["banner_ink"],
            backColor=PALETTE["banner_bg"],
            borderPadding=6,
            spaceAfter=6,
        ),
        warn_banner=ParagraphStyle(
            "RPT_WarnBanner",
            parent=base_ss["BodyText"],
            fontName=bold_font,
            fontSize=8.5,
            leading=11.5,
            textColor=PALETTE["warn_ink"],
            backColor=PALETTE["warn_bg"],
            borderPadding=5,
            spaceAfter=4,
        ),
        historical_banner=ParagraphStyle(
            "RPT_HistBanner",
            parent=base_ss["BodyText"],
            fontName=bold_font,
            fontSize=8.5,
            leading=11.5,
            textColor=PALETTE["alert_ink"],
            backColor=PALETTE["alert_bg"],
            borderPadding=5,
            spaceAfter=4,
        ),
        cell=ParagraphStyle(
            "RPT_Cell",
            parent=base_ss["BodyText"],
            fontName=base_font,
            fontSize=7.8,
            leading=10,
            textColor=PALETTE["ink"],
        ),
        cell_bold=ParagraphStyle(
            "RPT_CellBold",
            parent=base_ss["BodyText"],
            fontName=bold_font,
            fontSize=7.8,
            leading=10,
            textColor=PALETTE["ink"],
        ),
    )


def standard_table_style(bold_font: str, *, zebra: bool = True) -> TableStyle:
    cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), PALETTE["header_bg"]),
        ("FONTNAME", (0, 0), (-1, 0), bold_font),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("GRID", (0, 0), (-1, -1), 0.4, PALETTE["border"]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if zebra:
        cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALETTE["zebra_bg"]]))
    return TableStyle(cmds)
