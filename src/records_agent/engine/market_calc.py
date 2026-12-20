"""Market arithmetic: returns, sector exposure, drift and the news feed.

Every figure here is computable from the market file, and where the file has no
coverage there is no figure. The coverage check comes first in every function
for that reason -- an uncovered symbol must produce an absence, never a number
recalled from a model's memory.
"""
from __future__ import annotations

from decimal import Decimal

from ..data.book import ClientView
from ..data.market import MarketIndex
from . import numbers, temporal
from .results import Computation

ZERO = Decimal("0")
HUNDRED = Decimal("100")


def _uncovered(symbol: str) -> Computation:
    return Computation(
        missing=f"{symbol} is not in this dataset's coverage list, so no price, "
                f"sector or news is held for it here")


def symbol_return(market: MarketIndex, symbol: str, start: str, end: str) -> Computation:
    """Percentage return between two dates, from the monthly close series.

    Prices are month-start closes. A date between two points is answered from
    the most recent close on or before it, and the prose names the dates
    actually used.
    """
    if not market.is_covered(symbol):
        return _uncovered(symbol)

    opening, closing = market.price_on(symbol, start), market.price_on(symbol, end)
    for lookup, label, asked in ((opening, "start", start), (closing, "end", end)):
        if not lookup.usable:
            bounds = market.series_bounds(symbol)
            span = (f" The series runs {temporal.human_date(bounds[0])} to "
                    f"{temporal.human_date(bounds[1])}." if bounds else "")
            return Computation(
                missing=f"the close series for {symbol} does not cover the {label} "
                        f"of that period ({temporal.human_date(asked)}).{span}")

    assert opening.close is not None and closing.close is not None
    if opening.close == ZERO:
        return Computation(
            missing=f"the opening close for {symbol} is zero, so a percentage "
                    f"return is undefined")

    change = (closing.close / opening.close - 1) * HUNDRED
    carried = "carried" in (opening.status, closing.status)
    return Computation(
        value=numbers.percent(change),
        # The key cites the instrument itself for a market figure: the price
        # series has no per-observation record ids to cite.
        sources=[symbol],
        facts={
            "symbol": symbol, "return_pct": numbers.percent(change),
            "from_date_used": opening.as_of_date, "from_close": numbers.plain(opening.close),
            "to_date_used": closing.as_of_date, "to_close": numbers.plain(closing.close),
            "requested_from": start, "requested_to": end,
            "basis": "month-start closes", "carried_forward": carried,
        },
    )


def price_on(market: MarketIndex, symbol: str, date: str) -> Computation:
    """The close for ``symbol`` on ``date``.

    Past the end of the series there is no close, and presenting the last
    monthly point as "the close on that date" would be a fabricated figure.
    """
    if not market.is_covered(symbol):
        return _uncovered(symbol)
    lookup = market.price_on(symbol, date)
    if lookup.status == "past_series_end":
        return Computation(
            missing=f"the close series for {symbol} ends on "
                    f"{temporal.human_date(lookup.as_of_date)}, so no close is held "
                    f"for {temporal.human_date(date)}")
    if lookup.status == "before_series":
        bounds = market.series_bounds(symbol)
        start = temporal.human_date(bounds[0]) if bounds else "later"
        return Computation(
            missing=f"the close series for {symbol} begins on {start}, so no close "
                    f"is held for {temporal.human_date(date)}")
    if not lookup.usable:
        return _uncovered(symbol)
    assert lookup.close is not None
    return Computation(
        value=numbers.plain(lookup.close),
        sources=[symbol],
        facts={"symbol": symbol, "close": numbers.plain(lookup.close),
               "date_used": lookup.as_of_date, "requested_date": date,
               "basis": "month-start closes", "carried_forward": lookup.status == "carried"},
    )


def instrument_sector(market: MarketIndex, symbol: str) -> Computation:
    """Which sector an instrument belongs to."""
    instrument = market.instrument(symbol)
    if instrument is None:
        return _uncovered(symbol)
    return Computation(
        value=instrument.sector,
        sources=[symbol],
        facts={"symbol": symbol, "sector": instrument.sector,
               "industry": instrument.industry, "listed_on": instrument.listed_on,
               "currency": instrument.currency},
    )


def sector_exposure(client: ClientView, market: MarketIndex, sector: str) -> Computation:
    """Share of portfolio market value sitting in one sector, as a percentage.

    Weights are by market value from the positions snapshot, which is the only
    valuation basis the book carries.
    """
    if not market.known_sector(sector):
        return Computation(
            missing=f"{sector!r} is not a sector in this dataset; the sectors "
                    f"covered are {', '.join(sorted(market.sectors))}")

    total = client.portfolio_value()
    if total <= ZERO:
        return Computation(
            missing="the positions snapshot carries no market value for this account, "
                    "so a percentage of portfolio cannot be computed")

    matched = [p for p in client.positions if market.sector_of(p.symbol) == sector]
    value = sum((p.market_value_usd for p in matched), ZERO)
    share = value / total * HUNDRED
    return Computation(
        value=numbers.percent(share),
        # Only the positions that make up the exposure. Citing the whole
        # portfolio would pad the list past the allowance.
        sources=[p.id for p in matched],
        facts={
            "sector": sector, "exposure_pct": numbers.percent(share),
            "sector_value_usd": numbers.money(value),
            "portfolio_value_usd": numbers.money(total),
            "symbols": sorted(p.symbol for p in matched),
            "basis": "market value from the positions snapshot",
        },
    )


def rebalance_drift(client: ClientView, market: MarketIndex, symbol: str) -> Computation:
    """Distance from the agreed target allocation, in percentage points.

    This is arithmetic against a mandate already on file, and it is deliberately
    kept apart from advice: *how far* a holding sits from its target is a
    number, and *what the target ought to be* is a recommendation this service
    does not make.
    """
    targets, review_id = client.target_allocation()
    if review_id is None:
        return Computation(
            missing="no suitability review with a target allocation is on file for "
                    "this account, so there is no mandate to measure against")

    total = client.portfolio_value()
    if total <= ZERO:
        return Computation(
            missing="the positions snapshot carries no market value for this account, "
                    "so a portfolio weight cannot be computed")

    position = client.position(symbol)
    if position is None and symbol not in targets:
        return Computation(
            missing=f"{symbol} is neither held on this account nor named in the "
                    f"agreed target allocation")

    actual = (position.market_value_usd / total * HUNDRED) if position else ZERO
    target = Decimal(str(targets.get(symbol, "0")))
    drift = actual - target
    return Computation(
        value=numbers.percent(drift),
        sources=[position.id if position else client.id, review_id],
        facts={
            "symbol": symbol, "drift_pp": numbers.percent(drift),
            "actual_weight_pct": numbers.percent(actual),
            "target_weight_pct": numbers.percent(target),
            "direction": "underweight" if drift < ZERO else
                         ("overweight" if drift > ZERO else "on target"),
            "review": review_id,
            "basis": "market value from the positions snapshot against the agreed target",
        },
    )


def news_digest(market: MarketIndex, symbol: str, as_at: str | None = None) -> Computation:
    """News held for ``symbol`` on or before ``as_at``: how many, and what they say.

    The answer value is the count; the substance goes in the prose. Both are
    asked for together in this question shape, so both are produced together.
    """
    if not market.is_covered(symbol):
        return _uncovered(symbol)
    items = market.news_upto(symbol, as_at)
    return Computation(
        value=numbers.count(len(items)),
        sources=[item.id for item in items],
        facts={
            "symbol": symbol, "count": len(items), "as_at": as_at,
            "items": [
                {"id": item.id, "date": item.date, "headline": item.headline,
                 "body": item.body}
                for item in items
            ],
        },
    )
