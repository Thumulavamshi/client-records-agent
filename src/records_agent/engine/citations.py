"""The citation rule.

    Cite the records the answer relies on, by id. If an answer rests on more
    than six records, cite the client id instead: a figure derived from four
    hundred transactions is not made more auditable by four hundred citations.
    Citing records you did not use costs marks, so the allowance is the
    required set plus four; beyond that the citation marks halve.

Two consequences drive the implementation:

* **Reduce, never pad.** Citation accuracy is 40% of the marks on a grounded
  question and 30% on a multi-specialist one. The engine emits the exact set the
  answer rests on and nothing else -- "cite generously to be safe" is how a
  correct figure loses two fifths of its marks.
* **Count the records used, not the records shown.** A count of eight sell
  transactions rests on eight records and is cited as the client id, even
  though the answer itself is a single number.
"""
from __future__ import annotations

from typing import Iterable

#: More than this many underlying records and the client id stands in for them.
MAX_LISTED_RECORDS = 6


def cite(record_ids: Iterable[str], client_id: str) -> tuple[str, ...]:
    """Reduce the records an answer rests on to the citation list to publish.

    Args:
        record_ids: every record the figure was derived from. Duplicates and
            empty values are ignored.
        client_id: the scoped client, used when the set is too large to list.

    Returns:
        Either the sorted record ids, or a single-element tuple of the client
        id when more than six records are involved. Sorted for determinism:
        the stability dimension compares the citation *set* across two askings,
        and a stable order keeps the serialised response identical too.

    Examples:
        >>> cite(["txn_2", "txn_1"], "cli_1")
        ('txn_1', 'txn_2')
        >>> cite([f"txn_{n}" for n in range(7)], "cli_1")
        ('cli_1',)
    """
    unique = sorted({rid for rid in record_ids if rid})
    if not unique:
        return ()
    if len(unique) > MAX_LISTED_RECORDS:
        return (client_id,)
    return tuple(unique)


def merge(*groups: Iterable[str]) -> tuple[str, ...]:
    """Union of already-reduced citation lists, for multi-specialist answers.

    Each specialist reduces its own sources first, so a question spanning a
    thousand-transaction balance and two notes cites the client id *and* the
    two note ids -- which is what the answer actually rests on.
    """
    seen: set[str] = set()
    for group in groups:
        seen.update(rid for rid in group if rid)
    return tuple(sorted(seen))
