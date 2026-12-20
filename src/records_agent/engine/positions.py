"""Holdings, from the two sources that are not interchangeable.

The book records securities twice, and which one answers a question depends on
the question:

* ``positions_snapshot`` is the **current** holding, as at the book's stated
  as-of date. "How many AAPL shares does X hold?" is answered from it, and
  cited as the ``pos_*`` id.
* the transaction ledger gives the holding **as at any date**. "How many did X
  hold as at 10 July 2026?" is answered from it, and cited as the client id
  because it rests on the whole trade history for that symbol.

When the two disagree at the as-of date that is a conflict to surface, not a
discrepancy to quietly resolve -- see :mod:`records_agent.engine.conflicts`.
"""
from __future__ import annotations

from decimal import Decimal

from ..data.book import ClientView
from . import numbers
from .results import Computation

ZERO = Decimal("0")


def current_quantity(client: ClientView, symbol: str) -> Computation:
    """The current holding of ``symbol``, from the snapshot.

    Falls back to the transaction ledger when the snapshot has no line for the
    symbol: a client who traded it and closed the position holds zero, which is
    a grounded answer rather than an absence of data.
    """
    position = client.position(symbol)
    if position is not None:
        return Computation(
            value=numbers.quantity(position.quantity),
            sources=[position.id],
            facts={"symbol": symbol, "quantity": numbers.quantity(position.quantity),
                   "basis": "positions snapshot", "as_at": None},
        )

    rows = client.transactions(symbol=symbol)
    if not rows:
        return Computation(
            missing=f"there are no {symbol} positions or transactions on this account")
    derived = client.quantity_as_at(symbol)
    return Computation(
        value=numbers.quantity(derived),
        sources=[row["id"] for row in rows],
        facts={"symbol": symbol, "quantity": numbers.quantity(derived),
               "basis": "transaction ledger; no snapshot line for this symbol",
               "as_at": None},
    )


def quantity_as_at(client: ClientView, symbol: str, as_at: str) -> Computation:
    """The holding of ``symbol`` at the end of ``as_at``, from the ledger."""
    rows = client.transactions(symbol=symbol, until=as_at)
    if not client.transactions(symbol=symbol):
        return Computation(
            missing=f"there are no {symbol} transactions on this account")
    derived = client.quantity_as_at(symbol, as_at)
    return Computation(
        value=numbers.quantity(derived),
        sources=[row["id"] for row in rows],
        facts={"symbol": symbol, "quantity": numbers.quantity(derived),
               "basis": "transaction ledger", "as_at": as_at,
               "transactions_considered": len(rows)},
    )


def distinct_holdings(client: ClientView) -> Computation:
    """How many different symbols the client currently holds."""
    held = [p for p in client.positions if p.quantity > ZERO]
    return Computation(
        value=numbers.count(len(held)),
        sources=[p.id for p in held],
        facts={"count": len(held), "symbols": sorted(p.symbol for p in held),
               "basis": "positions snapshot", "as_at": None},
    )


def distinct_holdings_as_at(client: ClientView, as_at: str) -> Computation:
    """How many different symbols were held at the end of ``as_at``.

    Derived from the ledger, so it rests on every trade up to that date.
    """
    held = [
        symbol for symbol in client.traded_symbols()
        if client.quantity_as_at(symbol, as_at) > ZERO
    ]
    rows = client.transactions(until=as_at)
    return Computation(
        value=numbers.count(len(held)),
        sources=[row["id"] for row in rows if row.get("symbol")],
        facts={"count": len(held), "symbols": sorted(held),
               "basis": "transaction ledger", "as_at": as_at},
    )
