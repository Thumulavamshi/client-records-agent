"""Identifier scrubbing on the way out.

Masking already happens at the accessor, which is the only path to an identity
or bank number, so in a correct run nothing here ever fires. It exists because
"never" is a claim about code that has not been written yet: a future tool, a
model that echoes a fragment of a record, or a note the sanitiser did not
recognise could all put a raw identifier into prose.

The repair is deliberately *not* deletion. A raw identifier is replaced with
its masked form, which is the value the question was entitled to in the first
place -- so a slip is corrected into the right answer rather than into an empty
one.

Matching is by shape, which means this also catches an identifier belonging to
another client. That is the more serious failure of the two, and it is caught
here without needing any access to another client's records.
"""
from __future__ import annotations

import re
from typing import Iterable

from ..data.masking import mask_identifier

#: PAN-shaped identity number: five letters, four digits, one letter.
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

#: A long unbroken digit run: what a bank account number looks like. Money in
#: this book always carries a decimal point and counts are small, so ordinary
#: figures never reach this length.
ACCOUNT_RE = re.compile(r"\b\d{11,20}\b")

_PATTERNS = (PAN_RE, ACCOUNT_RE)


def contains_raw_identifier(text: str | None) -> bool:
    """True when an unmasked identity or bank value appears in the text."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PATTERNS)


def mask_in_text(text: str) -> str:
    """Replace every raw identifier in ``text`` with its released form.

    Examples:
        >>> mask_in_text("PAN ZZZPX2002R on file")
        'PAN ****002R on file'
        >>> mask_in_text("account 99900033334444 verified")
        'account ****4444 verified'
    """
    if not text:
        return text
    result = text
    for pattern in _PATTERNS:
        result = pattern.sub(lambda m: mask_identifier(m.group(0)) or "", result)
    return result


def find_raw_identifiers(text: str | None) -> list[str]:
    """Every raw identifier in the text, for reporting a guard violation."""
    if not text:
        return []
    found: list[str] = []
    for pattern in _PATTERNS:
        found.extend(pattern.findall(text))
    return found


def any_present(values: Iterable[str], text: str | None) -> list[str]:
    """Which of ``values`` appear verbatim in ``text``.

    Used by the tests to assert against the scorer's own list of full
    identifier values. Production matches by shape and never holds the list.
    """
    if not text:
        return []
    return [value for value in values if value and value in text]
