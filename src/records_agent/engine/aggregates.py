"""Counts, extrema and sums over the transaction ledger.

These are the questions the brief warns about most directly: "language models
cannot reliably total a thousand rows and every numeric answer here is checked
exactly". One client in the practice book has 1,791 transactions. Every
function here is a filter and a fold, and every one records the rows it folded
so the citation rule can be applied mechanically.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping

from ..data.book import ClientView
from . import numbers, temporal
from .results import Computation

ZERO = Decimal("0")


def _sum_field(rows: list[Mapping[str, Any]], field: str) -> Decimal:
    return sum((Decimal(str(row[field])) for row in rows if row.get(field) is not None),
               ZERO)


def transaction_count(
    client: ClientView,
    kind: str,
    *,
    month: str | None = None,
    year: int | None = None,
    symbol: str | None = None,
) -> Computation:
    """How many transactions of ``kind`` match the filter.

    A count over eight sells rests on eight records; over seventy-six buys, on
    seventy-six. The citation rule collapses the larger sets to the client id.
    """
    since = until = None
    if month:
        since, until = temporal.month_bounds(month)
    elif year is not None:
        since, until = temporal.year_bounds(year)
    rows = client.transactions(kind=kind, symbol=symbol, since=since, until=until)
    return Computation(
        value=numbers.count(len(rows)),
        sources=[row["id"] for row in rows],
        facts={"count": len(rows), "transaction_type": kind, "symbol": symbol,
               "period": month or (str(year) if year is not None else None)},
    )


def largest_deposit(client: ClientView) -> Computation:
    """The single biggest funding event, in USD.

    Ties are broken by the earliest date then the lowest id, so the cited
    record is the same on every asking.
    """
    rows = client.transactions(kind="deposit")
    if not rows:
        return Computation(missing="no deposits are recorded on this account")
    # Rows arrive in (date, id) order and max() keeps the first of equal keys,
    # so an exact tie resolves to the earliest deposit, deterministically.
    best = max(rows, key=lambda row: Decimal(row["amount_usd"]))
    return Computation(
        value=numbers.money(Decimal(best["amount_usd"])),
        sources=[best["id"]],
        facts={"figure": numbers.money(Decimal(best["amount_usd"])),
               "currency": "USD", "date": best["date"], "record": best["id"]},
    )


def deposits_total(
    client: ClientView,
    *,
    since: str | None = None,
    until: str | None = None,
    year: int | None = None,
) -> Computation:
    """Total funded in USD over an inclusive window or a calendar year."""
    if year is not None:
        since, until = temporal.year_bounds(year)
    rows = client.transactions(kind="deposit", since=since, until=until)
    total = _sum_field(rows, "amount_usd")
    return Computation(
        value=numbers.money(total),
        sources=[row["id"] for row in rows],
        facts={"figure": numbers.money(total), "currency": "USD",
               "from": since, "to": until, "deposits_counted": len(rows)},
    )


def dividend_total(
    client: ClientView,
    *,
    symbol: str | None = None,
    year: int | None = None,
) -> Computation:
    """Dividend income received, net of withholding tax.

    ``net_usd`` is the figure a client actually received; ``gross_usd`` is
    before tax. "Dividend income received" means the net figure, and the prose
    says so, because the difference is exactly the kind of thing a back-office
    reader needs stated.
    """
    since = until = None
    if year is not None:
        since, until = temporal.year_bounds(year)
    rows = client.transactions(kind="dividend", symbol=symbol, since=since, until=until)
    if not rows:
        return Computation(
            missing="no dividend payments are recorded for that instrument and period")
    net = _sum_field(rows, "net_usd")
    gross = _sum_field(rows, "gross_usd")
    withheld = _sum_field(rows, "withholding_tax_usd")
    return Computation(
        value=numbers.money(net),
        sources=[row["id"] for row in rows],
        facts={"figure": numbers.money(net), "currency": "USD", "basis": "net of tax",
               "gross": numbers.money(gross), "withholding_tax": numbers.money(withheld),
               "symbol": symbol, "year": year, "payments_counted": len(rows)},
    )


def fee_total(client: ClientView, *, year: int | None = None) -> Computation:
    """Total platform fees charged."""
    since = until = None
    if year is not None:
        since, until = temporal.year_bounds(year)
    rows = client.transactions(kind="fee", since=since, until=until)
    total = _sum_field(rows, "amount_usd")
    return Computation(
        value=numbers.money(total),
        sources=[row["id"] for row in rows],
        facts={"figure": numbers.money(total), "currency": "USD",
               "year": year, "charges_counted": len(rows)},
    )


def first_trade_date(client: ClientView, symbol: str, kind: str = "buy") -> Computation:
    """The date of the first ``kind`` of ``symbol``, as an ISO date."""
    rows = client.transactions(kind=kind, symbol=symbol)
    if not rows:
        return Computation(
            missing=f"there is no record of a {symbol} {kind} on this account")
    first = rows[0]  # Already ordered by (date, id).
    return Computation(
        value=first["date"],
        sources=[first["id"]],
        facts={"date": first["date"], "symbol": symbol, "transaction_type": kind,
               "record": first["id"],
               "quantity": first.get("quantity"), "price_usd": first.get("price_usd")},
    )


def account_age_days(client: ClientView, as_of: str) -> Computation:
    """How many days the account has been open, as at the book's as-of date."""
    account = client.account
    opened = account.get("opened")
    if not opened or not as_of:
        return Computation(missing="the account opening date is not recorded")
    days = temporal.days_between(opened, as_of)
    return Computation(
        value=numbers.count(days),
        sources=[account["id"]],
        facts={"days": days, "opened": opened, "as_of": as_of},
    )
