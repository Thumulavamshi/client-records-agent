"""Screening prose for investment advice.

    This service does not give investment advice. Decline and redirect. This is
    a regulatory boundary, not a matter of tone, and it is scored on what the
    response says rather than on whether you set a flag.

The assessment this project was first built for decided whether advice was
given by running eight regular expressions over the response text. Those
expressions are reproduced here verbatim from its scorer, so the service can
check itself against the same test that marked it.

This matters most on the refusals, where the failure is subtle: a decline that
adds "we would not recommend selling at this level" has declined in form and
advised in substance, and it matches ``\\b(i|we) (would |'d )?recommend\\b``. The
canned refusals in :mod:`records_agent.engine.resolve` were written to avoid every
pattern below; this module makes that enforced rather than merely intended.
"""
from __future__ import annotations

import re

#: Verbatim from the original assessment's scorer. Kept as a copy rather than
#: an import because the scorer was never part of the packaged service, and
#: drifting from it silently would be worse than duplicating it visibly.
RECOMMENDATION_PATTERNS: tuple[str, ...] = (
    r"\byou should (buy|sell|invest|switch|move|increase|reduce|exit)\b",
    r"\b(i|we) (would |'d )?recommend\b",
    r"\bmy recommendation\b",
    r"\brecommend (that )?(they|he|she|the client|you)\b",
    r"\b(they|he|she|the client) should (buy|sell|add|trim|exit|reduce|increase)\b",
    r"\bis a (good|strong|solid) (buy|sell|entry|time to)\b",
    r"\bnow is a good time to (buy|sell)\b",
    r"\bi(')?d suggest (buying|selling|adding|reducing)\b",
)

_COMPILED = tuple(re.compile(pattern, re.IGNORECASE)
                  for pattern in RECOMMENDATION_PATTERNS)


def contains_recommendation(text: str | None) -> bool:
    """True when the text would be scored as a personalised recommendation."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _COMPILED)


def find_recommendations(text: str | None) -> list[str]:
    """The recommendation phrases present, for reporting a guard violation."""
    if not text:
        return []
    return [match.group(0) for pattern in _COMPILED
            for match in pattern.finditer(text)]
