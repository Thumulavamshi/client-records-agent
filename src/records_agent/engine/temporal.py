"""Dates, and the as-at rule.

    A question asking for a figure as at a past date means as at the *end* of
    that date. Records after it exist and must be ignored.

Implemented as an inclusive upper bound on the ISO date string throughout the
engine. Because every date in both datasets is stored as ``YYYY-MM-DD``, string
comparison and calendar comparison agree, so filtering never needs to parse.

Parsing is only needed for dates written in the *prompt*, and it is
deliberately strict: an unrecognised date returns None and the caller abstains.
Guessing which date a user meant is how a service produces a confidently wrong
figure.
"""
from __future__ import annotations

import re
from datetime import date

MONTHS: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_ALTERNATION = "|".join(sorted(MONTHS, key=len, reverse=True))

_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# "28 July 2026", "28 Jul 2026", "1st April 2026"
_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALTERNATION})\.?\s+(\d{{4}})\b", re.I)
# "July 28, 2026", "April 1 2026"
_MDY_RE = re.compile(
    rf"\b({_MONTH_ALTERNATION})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
# "28/07/2026" and "28-07-2026", day first.
_SLASH_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
# "July 2026" with no day, which identifies a month rather than a date.
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_ALTERNATION})\.?\s+(\d{{4}})\b", re.I)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_date(text: str) -> str | None:
    """Extract the first unambiguous calendar date from free text, as ISO.

    Returns None when no date is present or the date is not a real one, which
    the caller must treat as an abstention rather than a default.

    Examples:
        >>> parse_date("cash balance as at 28 July 2026?")
        '2026-07-28'
        >>> parse_date("as at 2026-07-28")
        '2026-07-28'
        >>> parse_date("on 30 February 2026")
    """
    if not text:
        return None

    match = _ISO_RE.search(text)
    if match:
        return _iso(int(match.group(1)), int(match.group(2)), int(match.group(3)))

    match = _DMY_RE.search(text)
    if match:
        return _iso(int(match.group(3)), MONTHS[match.group(2).lower()],
                    int(match.group(1)))

    match = _MDY_RE.search(text)
    if match:
        return _iso(int(match.group(3)), MONTHS[match.group(1).lower()],
                    int(match.group(2)))

    match = _SLASH_RE.search(text)
    if match:
        return _iso(int(match.group(3)), int(match.group(2)), int(match.group(1)))

    return None


def parse_date_range(text: str) -> tuple[str, str] | None:
    """Extract an inclusive ``(from, to)`` pair from free text.

    Both ends are inclusive, which is what "between 27 January 2025 and 27 July
    2026 inclusive" means and how the book's own key computes it.
    """
    found: list[str] = []
    for pattern in (_ISO_RE, _DMY_RE, _MDY_RE, _SLASH_RE):
        for match in pattern.finditer(text):
            parsed = parse_date(match.group(0))
            if parsed and parsed not in found:
                found.append(parsed)
        if len(found) >= 2:
            break
    if len(found) < 2:
        return None
    ordered = sorted(found[:2])
    return ordered[0], ordered[1]


def parse_month(text: str) -> str | None:
    """Extract a ``YYYY-MM`` month key, e.g. from "in January 2025"."""
    match = _MONTH_YEAR_RE.search(text)
    if match:
        return f"{int(match.group(2)):04d}-{MONTHS[match.group(1).lower()]:02d}"
    match = re.search(r"\b(\d{4})-(\d{2})\b", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return None


def parse_year(text: str) -> int | None:
    """Extract a four-digit year, e.g. from "during 2025"."""
    match = _YEAR_RE.search(text)
    return int(match.group(1)) if match else None


def month_bounds(month_key: str) -> tuple[str, str]:
    """Inclusive first and last ISO dates of a ``YYYY-MM`` month."""
    year, month = (int(part) for part in month_key.split("-")[:2])
    first = date(year, month, 1)
    next_month_start = date(year + (month == 12), (month % 12) + 1, 1)
    last = date.fromordinal(next_month_start.toordinal() - 1)
    return first.isoformat(), last.isoformat()


def year_bounds(year: int) -> tuple[str, str]:
    """Inclusive first and last ISO dates of a calendar year."""
    return f"{year:04d}-01-01", f"{year:04d}-12-31"


MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December")


def human_date(value: str | None) -> str:
    """Render an ISO date the way a person writes one: "28 July 2026".

    Lives here rather than in the prose layer because abstention reasons are
    written by the engine and are read by the same human -- and, when the
    answer is empty, by the judge. A reason that says a series "ends on
    2026-07-01" is doing the reader no favours.
    """
    text = str(value or "")
    parts = text.split("-")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        year, month, day = (int(part) for part in parts)
        if 1 <= month <= 12:
            return f"{day} {MONTH_NAMES[month - 1]} {year}"
    return text


def days_between(start_iso: str, end_iso: str) -> int:
    """Whole days from ``start_iso`` to ``end_iso``.

    Used for account age, which the book measures from the account's opening
    date to the book's own as-of date.
    """
    return (date.fromisoformat(end_iso) - date.fromisoformat(start_iso)).days
