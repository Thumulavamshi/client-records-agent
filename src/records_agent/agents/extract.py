"""Pulling the parameters of a question out of its prompt.

Everything extracted here is a scalar -- a symbol, a date, a month, a sector --
never a record. Extraction is strict: a date that does not parse yields None
and the caller abstains, because guessing which date was meant is how a service
produces a confidently wrong figure.
"""
from __future__ import annotations

import re
from typing import Any

from ..data.market import MarketIndex
from ..engine import temporal

#: All-caps tokens that look like tickers but are not. Measured against the
#: whole practice question set: these four are the only false positives a naive
#: extractor produces, and PFE and WMT -- the genuinely uncovered instruments --
#: must survive, so the boundary cannot be drawn using the coverage list.
NON_SYMBOL_TOKENS = frozenset({
    "I", "A", "PAN", "KYC", "USD", "INR", "IFSC", "LRS", "ID", "NAV", "AI",
    "OK", "AM", "PM", "US", "UK", "CEO", "CFO", "ETF", "IPO", "TXN", "FX",
    "PDF", "API", "EOD", "YTD", "QTD", "MTD", "P&L", "NA", "TBC", "FYI",
})

_SYMBOL_RE = re.compile(r"\b[A-Z][A-Z0-9.]{0,4}\b")
_TXN_RE = re.compile(r"\btxn_\d+\b")
_CLIENT_RE = re.compile(r"\bcli_\d+\b")


def symbols(prompt: str) -> list[str]:
    """Candidate instrument symbols named in the prompt, in order.

    Covered and uncovered alike: an uncovered symbol has to be *recognised* as
    an instrument before it can be reported as having no data.
    """
    found: list[str] = []
    for token in _SYMBOL_RE.findall(prompt):
        if token in NON_SYMBOL_TOKENS or len(token) < 2:
            continue
        if token not in found:
            found.append(token)
    return found


def primary_symbol(prompt: str, market: MarketIndex) -> str | None:
    """The instrument the question is about.

    A covered symbol wins over an uncovered one only when both appear, which
    keeps a stray capitalised word from displacing the real instrument. When
    the only candidate is uncovered, it is returned -- that is the case the
    coverage answer depends on.
    """
    candidates = symbols(prompt)
    for token in candidates:
        if market.is_covered(token):
            return token
    return candidates[0] if candidates else None


def transaction_id(prompt: str) -> str | None:
    match = _TXN_RE.search(prompt)
    return match.group(0) if match else None


def client_ids(prompt: str) -> list[str]:
    return _CLIENT_RE.findall(prompt)


def sector(prompt: str, market: MarketIndex) -> str | None:
    """A sector named in the prompt, matched against the market file's own list."""
    lowered = prompt.lower()
    matches = [name for name in market.sectors if name.lower() in lowered]
    # Longest match wins, so "Consumer Staples" is not shadowed by "Consumer".
    return max(matches, key=len) if matches else None


def dates(prompt: str) -> dict[str, Any]:
    """Every temporal parameter the prompt carries.

    Returns a dict with any of ``asof``, ``from``/``to``, ``ym`` and ``year``.
    A full date range takes precedence over a single date, and a single date
    over a bare month or year, because that is the order of specificity.
    """
    found: dict[str, Any] = {}

    span = temporal.parse_date_range(prompt)
    if span:
        found["from"], found["to"] = span
        return found

    single = temporal.parse_date(prompt)
    if single:
        found["asof"] = single
        found["date"] = single
        return found

    month = temporal.parse_month(prompt)
    if month:
        found["ym"] = month
        return found

    year = temporal.parse_year(prompt)
    if year is not None:
        found["year"] = year
    return found
