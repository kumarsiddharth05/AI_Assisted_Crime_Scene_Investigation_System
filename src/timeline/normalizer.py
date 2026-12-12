"""100% deterministic pure-Python temporal normalizer (zero LLM, zero datetime.now())."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.timeline.models import NormalizedTemporal, TimelineEvent

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_UNKNOWN_TERMS = frozenset({
    "", "unknown", "time unknown", "date unknown", "not known", "unclear", "n/a", "none",
})

_APPROX_PREFIX_RE = re.compile(
    r"^\s*(?:around|approximately|approx\.?|about|roughly|~|circa)\s+(.+?)\s*$",
    re.IGNORECASE,
)

_RELATIVE_PATTERNS = re.compile(
    r"\b(?:previous\s+(?:evening|night|day|morning|afternoon)|"
    r"yesterday|last\s+night|earlier(?:\s+that\s+\w+)?|"
    r"before\s+the\b|after\s+the\b|later\s+that\b|"
    r"shortly\s+(?:before|after))\b",
    re.IGNORECASE,
)

_ISO_DT_RE = re.compile(
    r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})"
    r"(?:[T\s](?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
    r"(?P<tz>Z|[+-]\d{2}:\d{2}|[A-Za-z_]+/[A-Za-z_]+)?)?$"
)

_DATE_DMY_RE = re.compile(
    r"\b(?P<d>\d{1,2})\s+(?P<mon>[A-Za-z]+)(?:\s+(?P<y>\d{4}))?\b"
)
_DATE_MDY_RE = re.compile(
    r"\b(?P<mon>[A-Za-z]+)\s+(?P<d>\d{1,2})(?:,?\s+(?P<y>\d{4}))?\b"
)

_TIME_PART = r"(?P<h>\d{1,2})(?::(?P<m>\d{2}))?(?::(?P<s>\d{2}))?\s*(?P<ap>AM|PM)?"
_INTERVAL_BETWEEN_RE = re.compile(
    rf"\bbetween\s+(?P<h1>\d{{1,2}})(?::(?P<m1>\d{{2}}))?\s*(?P<ap1>AM|PM)?\s+and\s+(?P<h2>\d{{1,2}})(?::(?P<m2>\d{{2}}))?\s*(?P<ap2>AM|PM)?\b",
    re.IGNORECASE,
)
_INTERVAL_FROM_RE = re.compile(
    rf"\b(?:from\s+)?(?P<h1>\d{{1,2}})(?::(?P<m1>\d{{2}}))?\s*(?P<ap1>AM|PM)?\s*(?:-|–|—|to)\s*(?P<h2>\d{{1,2}})(?::(?P<m2>\d{{2}}))?\s*(?P<ap2>AM|PM)?\b",
    re.IGNORECASE,
)

_SINGLE_TIME_RE = re.compile(
    r"\b(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?\s*(?P<ap>AM|PM)?\b|"
    r"\b(?P<h2>\d{1,2})\s*(?P<ap2>AM|PM)\b",
    re.IGNORECASE,
)


def _to_24h(h: int, m: int, s: int, ap: str | None) -> tuple[int, int, int] | None:
    if m < 0 or m > 59 or s < 0 or s > 59:
        return None
    if ap:
        ap_u = ap.upper()
        if h < 1 or h > 12:
            return None
        if ap_u == "AM":
            h = 0 if h == 12 else h
        else:
            h = 12 if h == 12 else h + 12
    else:
        if h < 0 or h > 23:
            return None
    return h, m, s


def _parse_date_fragment(text: str) -> tuple[int | None, int, int] | None:
    iso_m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if iso_m:
        y, mo, d = int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))
        if _valid_ymd(y, mo, d):
            return y, mo, d

    for m in _DATE_DMY_RE.finditer(text):
        mon_num = _MONTHS.get(m.group("mon").lower())
        if mon_num is not None:
            d = int(m.group("d"))
            y = int(m.group("y")) if m.group("y") else None
            if _valid_ymd(y or 2024, mon_num, d):
                return y, mon_num, d

    for m in _DATE_MDY_RE.finditer(text):
        mon_num = _MONTHS.get(m.group("mon").lower())
        if mon_num is not None:
            d = int(m.group("d"))
            y = int(m.group("y")) if m.group("y") else None
            if _valid_ymd(y or 2024, mon_num, d):
                return y, mon_num, d

    return None


def _valid_ymd(y: int, m: int, d: int) -> bool:
    try:
        datetime(y, m, d)
        return True
    except ValueError:
        return False


def _parse_tz(tz_str: str | None) -> tuple[timezone | ZoneInfo | None, str | None]:
    if not tz_str:
        return None, None
    if tz_str.upper() in ("Z", "UTC"):
        return timezone.utc, "UTC"
    if re.fullmatch(r"[+-]\d{2}:\d{2}", tz_str):
        dt = datetime.fromisoformat(f"2026-01-01T00:00:00{tz_str}")
        return dt.tzinfo, tz_str  # type: ignore[return-value]
    try:
        zi = ZoneInfo(tz_str)
        return zi, tz_str
    except ZoneInfoNotFoundError:
        return None, None


def _build_sort_key(
    *,
    y: int | None,
    mo: int | None,
    d: int | None,
    h: int | None,
    mi: int | None,
    s: int | None,
    tz_obj: timezone | ZoneInfo | None = None,
) -> str | None:
    if y is not None and mo is not None and d is not None:
        if h is not None and mi is not None:
            sec = s or 0
            if tz_obj is not None:
                dt_utc = datetime(y, mo, d, h, mi, sec, tzinfo=tz_obj).astimezone(timezone.utc)
                return f"0|{dt_utc.strftime('%Y-%m-%d')}|{dt_utc.strftime('%H:%M:%S')}"
            return f"0|{y:04d}-{mo:02d}-{d:02d}|{h:02d}:{mi:02d}:{sec:02d}"
        return f"0|{y:04d}-{mo:02d}-{d:02d}|00:00:00|date_only"
    if h is not None and mi is not None:
        return f"1|{h:02d}:{mi:02d}:{(s or 0):02d}"
    if mo is not None and d is not None:
        return f"2|{mo:02d}-{d:02d}"
    return None


def normalize_temporal_expression(
    expression: str | None,
    *,
    declared_precision: str | None = None,
    declared_normalized: str | None = None,
) -> NormalizedTemporal:
    """Deterministically normalize a temporal expression without using the system clock."""
    raw = (expression or "").strip()
    if raw.lower() in _UNKNOWN_TERMS:
        return NormalizedTemporal(
            original_expression=raw or "unknown",
            normalized_start=None,
            normalized_end=None,
            precision="unknown",
            sort_key=None,
            date_known=False,
            timezone_known=False,
            timezone_label=None,
        )

    is_approx = declared_precision == "approximate"
    inner = raw
    approx_m = _APPROX_PREFIX_RE.match(raw)
    if approx_m:
        is_approx = True
        inner = approx_m.group(1).strip()

    # Strip leading "on " / "at "
    inner_clean = re.sub(r"^\s*(?:on|at)\s+", "", inner, flags=re.IGNORECASE).strip()

    # 1. Exact ISO-8601 check
    iso_m = _ISO_DT_RE.match(inner_clean)
    if iso_m:
        y, mo, d = int(iso_m.group("y")), int(iso_m.group("m")), int(iso_m.group("d"))
        if _valid_ymd(y, mo, d):
            if iso_m.group("H") is None:
                return NormalizedTemporal(
                    original_expression=raw,
                    normalized_start=f"{y:04d}-{mo:02d}-{d:02d}",
                    normalized_end=None,
                    precision="approximate" if is_approx else "date_only",
                    sort_key=_build_sort_key(y=y, mo=mo, d=d, h=None, mi=None, s=None),
                    date_known=True,
                    timezone_known=False,
                    timezone_label=None,
                )
            hh, mm = int(iso_m.group("H")), int(iso_m.group("M"))
            ss = int(iso_m.group("S")) if iso_m.group("S") else 0
            if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
                tz_raw = iso_m.group("tz")
                tz_obj, tz_label = _parse_tz(tz_raw)
                sec_part = f":{ss:02d}" if iso_m.group("S") else ""
                tz_part = tz_raw if tz_raw else ""
                norm_str = f"{y:04d}-{mo:02d}-{d:02d}T{hh:02d}:{mm:02d}{sec_part}{tz_part}"
                return NormalizedTemporal(
                    original_expression=raw,
                    normalized_start=norm_str,
                    normalized_end=None,
                    precision="approximate" if is_approx else "exact",
                    sort_key=_build_sort_key(y=y, mo=mo, d=d, h=hh, mi=mm, s=ss, tz_obj=tz_obj),
                    date_known=True,
                    timezone_known=tz_obj is not None,
                    timezone_label=tz_label,
                )

    date_frag = _parse_date_fragment(inner_clean)

    # 2. Intervals
    iv_m = _INTERVAL_BETWEEN_RE.search(inner_clean) or _INTERVAL_FROM_RE.search(inner_clean)
    if iv_m:
        h1, m1, ap1 = int(iv_m.group("h1")), int(iv_m.group("m1") or 0), iv_m.group("ap1")
        h2, m2, ap2 = int(iv_m.group("h2")), int(iv_m.group("m2") or 0), iv_m.group("ap2")
        if ap1 is None and ap2 is not None and h1 <= h2:
            ap1 = ap2
        t1 = _to_24h(h1, m1, 0, ap1)
        t2 = _to_24h(h2, m2, 0, ap2)
        if t1 is not None and t2 is not None:
            if date_frag is not None and date_frag[0] is not None:
                y, mo, d = date_frag[0], date_frag[1], date_frag[2]
                s_iso = f"{y:04d}-{mo:02d}-{d:02d}T{t1[0]:02d}:{t1[1]:02d}"
                e_iso = f"{y:04d}-{mo:02d}-{d:02d}T{t2[0]:02d}:{t2[1]:02d}"
                return NormalizedTemporal(
                    original_expression=raw,
                    normalized_start=s_iso,
                    normalized_end=e_iso,
                    precision="interval",
                    sort_key=_build_sort_key(y=y, mo=mo, d=d, h=t1[0], mi=t1[1], s=0),
                    date_known=True,
                    timezone_known=False,
                    timezone_label=None,
                )
            return NormalizedTemporal(
                original_expression=raw,
                normalized_start=f"{t1[0]:02d}:{t1[1]:02d}",
                normalized_end=f"{t2[0]:02d}:{t2[1]:02d}",
                precision="interval",
                sort_key=_build_sort_key(y=None, mo=None, d=None, h=t1[0], mi=t1[1], s=0),
                date_known=False,
                timezone_known=False,
                timezone_label=None,
            )

    # 3. Single time (with or without date)
    tm_m = _SINGLE_TIME_RE.search(inner_clean)
    if tm_m:
        if tm_m.group("h") is not None:
            h, mi = int(tm_m.group("h")), int(tm_m.group("m"))
            sec = int(tm_m.group("s") or 0)
            ap = tm_m.group("ap")
        else:
            h, mi, sec = int(tm_m.group("h2")), 0, 0
            ap = tm_m.group("ap2")
        t = _to_24h(h, mi, sec, ap)
        if t is not None:
            if date_frag is not None and date_frag[0] is not None:
                y, mo, d = date_frag[0], date_frag[1], date_frag[2]
                norm_str = f"{y:04d}-{mo:02d}-{d:02d}T{t[0]:02d}:{t[1]:02d}"
                return NormalizedTemporal(
                    original_expression=raw,
                    normalized_start=norm_str,
                    normalized_end=None,
                    precision="approximate" if is_approx else "exact",
                    sort_key=_build_sort_key(y=y, mo=mo, d=d, h=t[0], mi=t[1], s=t[2]),
                    date_known=True,
                    timezone_known=False,
                    timezone_label=None,
                )
            return NormalizedTemporal(
                original_expression=raw,
                normalized_start=f"{t[0]:02d}:{t[1]:02d}",
                normalized_end=None,
                precision="approximate" if is_approx else "exact",
                sort_key=_build_sort_key(y=None, mo=None, d=None, h=t[0], mi=t[1], s=t[2]),
                date_known=False,
                timezone_known=False,
                timezone_label=None,
            )

    # 4. Date-only (with or without year)
    if date_frag is not None:
        y, mo, d = date_frag
        if y is not None:
            return NormalizedTemporal(
                original_expression=raw,
                normalized_start=f"{y:04d}-{mo:02d}-{d:02d}",
                normalized_end=None,
                precision="approximate" if is_approx else "date_only",
                sort_key=_build_sort_key(y=y, mo=mo, d=d, h=None, mi=None, s=None),
                date_known=True,
                timezone_known=False,
                timezone_label=None,
            )
        return NormalizedTemporal(
            original_expression=raw,
            normalized_start=f"--{mo:02d}-{d:02d}",
            normalized_end=None,
            precision="approximate" if is_approx else "date_only",
            sort_key=_build_sort_key(y=None, mo=mo, d=d, h=None, mi=None, s=None),
            date_known=False,
            timezone_known=False,
            timezone_label=None,
        )

    # 5. Relative expressions
    if declared_precision == "relative" or _RELATIVE_PATTERNS.search(raw):
        return NormalizedTemporal(
            original_expression=raw,
            normalized_start=None,
            normalized_end=None,
            precision="relative",
            sort_key=None,
            date_known=False,
            timezone_known=False,
            timezone_label=None,
        )

    # 6. Honest fallback
    return NormalizedTemporal(
        original_expression=raw,
        normalized_start=None,
        normalized_end=None,
        precision="unknown",
        sort_key=None,
        date_known=False,
        timezone_known=False,
        timezone_label=None,
    )


def _comparable_bounds(ev: TimelineEvent) -> tuple[str, int, int] | None:
    """Return (domain, start_seconds, end_seconds) if comparable for overlap checks."""
    if not ev.normalized_start or not ev.sort_key:
        return None
    tier = ev.sort_key.split("|", 1)[0]
    if tier == "0" and "T" in ev.normalized_start:
        try:
            dt_s = datetime.fromisoformat(ev.normalized_start)
            s_sec = int(dt_s.timestamp()) if dt_s.tzinfo else int(dt_s.replace(tzinfo=timezone.utc).timestamp())
            if ev.normalized_end and "T" in ev.normalized_end:
                dt_e = datetime.fromisoformat(ev.normalized_end)
                e_sec = int(dt_e.timestamp()) if dt_e.tzinfo else int(dt_e.replace(tzinfo=timezone.utc).timestamp())
            else:
                e_sec = s_sec
            return ("dated", s_sec, max(s_sec, e_sec))
        except ValueError:
            return None
    if tier == "1" and re.fullmatch(r"\d{2}:\d{2}", ev.normalized_start):
        h1, m1 = map(int, ev.normalized_start.split(":"))
        s_sec = h1 * 3600 + m1 * 60
        if ev.normalized_end and re.fullmatch(r"\d{2}:\d{2}", ev.normalized_end):
            h2, m2 = map(int, ev.normalized_end.split(":"))
            e_sec = h2 * 3600 + m2 * 60
        else:
            e_sec = s_sec
        return ("time_only", s_sec, max(s_sec, e_sec))
    return None


def intervals_overlap(event_a: TimelineEvent, event_b: TimelineEvent) -> bool:
    """Deterministically check whether two comparable events/intervals overlap."""
    b_a = _comparable_bounds(event_a)
    b_b = _comparable_bounds(event_b)
    if b_a is None or b_b is None:
        return False
    if b_a[0] != b_b[0]:
        return False
    # Exclude point-to-point identical exact timestamps unless at least one is an interval
    is_iv = (event_a.normalized_end is not None) or (event_b.normalized_end is not None)
    if not is_iv and b_a[1] == b_a[2] == b_b[1] == b_b[2]:
        return True
    return b_a[1] <= b_b[2] and b_b[1] <= b_a[2]
