"""The shape every engine computation returns.

A computation carries both the figure and *the records it was derived from*.
Keeping them together is what makes the citation rule mechanical rather than a
judgement call made later, and it makes an uncited figure impossible to
construct.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Computation:
    """One computed figure and its provenance.

    Attributes:
        value: the figure as it will appear in ``answer_value``, or None when
            the data does not support one.
        sources: every record id the figure was derived from, before the
            citation cardinality rule is applied.
        facts: structured detail for prose. Safe to send to a model:
            identifiers are already masked and record text already sanitised.
        missing: set when the figure is unavailable, explaining what is absent.
            A computation with ``missing`` set becomes an abstention.
    """

    value: str | None = None
    sources: Sequence[str] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)
    missing: str | None = None

    @property
    def available(self) -> bool:
        return self.missing is None and self.value is not None
