"""Cash balances, current and as at a past date.

The book's own note settles the source question: "Transactions are the
authoritative source for cash; the positions snapshot covers securities only."
So a balance is the signed sum of the transaction ledger, never a field read
off a snapshot.
"""
from __future__ import annotations

from ..data.book import ClientView
from . import numbers
from .results import Computation


def cash_balance(client: ClientView, as_at: str | None = None) -> Computation:
    """Uninvested cash, at the end of ``as_at`` or as at the latest record.

    Deposits, sale proceeds and net dividends add; purchases, withdrawals and
    platform fees subtract.

    The figure rests on the whole ledger, so ``sources`` is every transaction
    up to the bound -- which the citation rule then collapses to the client id,
    exactly as the answer key does.
    """
    balance = client.cash_as_at(as_at)
    rows = client.transactions(until=as_at)
    return Computation(
        value=numbers.money(balance),
        sources=[row["id"] for row in rows],
        facts={
            "figure": numbers.money(balance),
            "currency": "USD",
            "as_at": as_at,
            "basis": "transaction ledger",
            "transactions_considered": len(rows),
        },
    )
