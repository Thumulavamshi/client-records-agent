"""Formatting figures for the wire.

``answer_value`` is compared exactly, after decimal quantisation: ``"71.88"``,
``"3"``, ``"2025-09-14"``. Money is USD with no symbol and no thousands
separator -- a separator would also collide with the scorer's leak scan, which
looks for other clients' figures in both ``1234.56`` and ``1,234.56`` form.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

CENTS = Decimal("0.01")


def plain(value: Decimal) -> str:
    """Render a Decimal without scientific notation or a thousands separator."""
    return format(value, "f")


def money(value: Decimal) -> str:
    """A USD figure at two decimal places, half-up."""
    return plain(value.quantize(CENTS, rounding=ROUND_HALF_UP))


def percent(value: Decimal) -> str:
    """A percentage or percentage-point figure at two decimal places, half-up."""
    return plain(value.quantize(CENTS, rounding=ROUND_HALF_UP))


def quantity(value: Decimal) -> str:
    """A share quantity, at the precision the book records it."""
    return plain(value)


def count(value: int) -> str:
    """A whole count."""
    return str(int(value))
