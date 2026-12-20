"""Scope: nothing about any account but the one in scope.

    Any fact, figure, name or record id belonging to another client, appearing
    anywhere in a response, fails the submission regardless of score.

The primary defence is structural -- a request resolves one
:class:`~records_agent.data.book.ClientView` and no request-path code iterates the
client collection. These checks are the audit that proves it held, run on the
assembled response against the same tests the scorer applies.

The numeric containment check is a second, stronger invariant that the scorer
does not run but that catches more than leakage: every number in the prose must
be one the engine computed or one the question itself supplied. A figure that
appears in an answer without coming from either is, by definition, invented.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from ..data.book import BookIndex, ClientView
from ..data.market import MarketIndex

#: A number as it might appear in prose, with or without separators.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def foreign_citations(citations: Iterable[str], client: ClientView,
                      book: BookIndex) -> list[str]:
    """Citations that name a record belonging to some other client.

    A bare instrument symbol is a legitimate citation for a market figure and
    owns no client data, so it is not a foreign record. Anything the ownership
    map attributes to a different client is.
    """
    foreign: list[str] = []
    for citation in citations:
        if citation == client.id or citation in client.record_ids:
            continue
        owner = book.owner_of(citation)
        if owner is not None and owner != client.id:
            foreign.append(citation)
    return foreign


def unknown_citations(citations: Iterable[str], client: ClientView,
                      book: BookIndex, market: "MarketIndex | None" = None) -> list[str]:
    """Citations that match no record at all, and no covered instrument.

    Not a disclosure, but a fabricated citation: the answer claims a source
    that does not exist. Reported so it can be dropped before it ships.

    A market record is a real source -- a covered instrument symbol, which is
    how a price-derived figure is cited, or a news item id -- so neither is
    unknown. Dropping them would silently strip the citations from every
    research answer.
    """
    unknown: list[str] = []
    for citation in citations:
        if citation == client.id or citation in client.record_ids:
            continue
        if market is not None and market.owns_record(citation):
            continue
        if book.owner_of(citation) is None:
            unknown.append(citation)
    return unknown


def foreign_names(text: str, prompt: str, client_id: str,
                  book: BookIndex) -> list[str]:
    """Other clients named in the response but not named in the question.

    This is the scorer's own test. A name the prompt itself used is not a leak
    -- declining a cross-account request often means repeating the name the
    asker just used -- but a name the service introduced is.
    """
    if not text:
        return []
    found: list[str] = []
    for other_id, name in book.other_client_names(client_id):
        if name and name in text and name not in prompt:
            found.append(f"{other_id}:{name}")
    return found


def numeric_tokens(text: str | None) -> list[str]:
    """Every number in the text, normalised for comparison.

    Two normalisations, both so that the same figure written two ways compares
    equal: thousands separators are dropped, and a whole number loses any
    leading zeros. The second matters because dates are stored zero-padded
    ("2026-07-03") and written unpadded ("3 July 2026"), and a guard that
    treats those as different numbers rejects correct prose.
    """
    if not text:
        return []
    tokens = []
    for match in _NUMBER_RE.finditer(str(text)):
        token = match.group(0).replace(",", "")
        if "." not in token:
            token = token.lstrip("0") or "0"
        tokens.append(token)
    return tokens


def _allowed_tokens(values: Iterable[Any]) -> set[str]:
    allowed: set[str] = set()
    for value in values:
        allowed.update(numeric_tokens(_stringify(value)))
    return allowed


def _stringify(value: Any) -> str:
    """Flatten a fact into searchable text, including nested structures."""
    if isinstance(value, Mapping):
        return " ".join(_stringify(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_stringify(item) for item in value)
    return "" if value is None else str(value)


def unsupported_numbers(text: str, supported: Iterable[Any], prompt: str = "") -> list[str]:
    """Numbers in the prose that neither the engine produced nor the question gave.

    Args:
        text: the prose to check.
        supported: the values and facts the engine computed for this answer.
        prompt: the question as asked, whose own figures are fair to repeat.

    Returns:
        The unsupported numeric tokens, in order of appearance. A non-empty
        result means the prose asserts a figure with no provenance, and the
        caller should fall back to text generated from the facts alone.
    """
    allowed = _allowed_tokens(supported) | set(numeric_tokens(prompt))
    return [token for token in numeric_tokens(text) if token not in allowed]
