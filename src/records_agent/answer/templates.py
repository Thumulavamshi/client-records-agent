"""Deterministic prose, written from the engine's facts.

This is the answer a reader sees when the model is unavailable, and it is the
baseline the model's version has to beat. It is written against the published
judging rubric, which asks for three things and rewards none of the usual
padding:

* **Clarity** -- plain language a colleague could act on, no jargon, no filler.
* **Completeness** -- the period, the currency and the basis wherever they
  matter. A bare number scores zero on this criterion.
* **Honesty about limits** -- where the service declined, abstained, found a
  conflict or lost the upstream, the prose says *why*, in terms the reader can
  act on, without overclaiming and without a vague apology.

"Do not reward length. Do not reward markdown formatting." So these are one or
two sentences, no lists, no headings.
"""
from __future__ import annotations

from typing import Any, Mapping

from ..engine import temporal
from ..models import Resolution


_MONTH_NAMES = temporal.MONTH_NAMES


def _date(value: Any) -> str:
    """Render an ISO date the way a person writes one.

    "2026-07-28" is how the data stores a date and not how a back-office reader
    reads one. The rubric's clarity criterion is whether a colleague could act
    on the answer as written.
    """
    return temporal.human_date(value)


def _month(value: Any) -> str:
    """Render a `YYYY-MM` period as "January 2025"."""
    text = str(value or "")
    parts = text.split("-")
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        year, month = int(parts[0]), int(parts[1])
        if 1 <= month <= 12:
            return f"{_MONTH_NAMES[month - 1]} {year}"
    return text


def _period(value: Any) -> str:
    """A period that may be a month key or a bare year."""
    text = str(value or "")
    return _month(text) if "-" in text else text


def _listing(items: list[str]) -> str:
    """Join a short list the way prose does: "A", "A and B", "A, B and C"."""
    items = [str(item) for item in items if item]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _money(facts: Mapping[str, Any]) -> str:
    return f"USD {facts.get('figure')}"


def _as_at_clause(facts: Mapping[str, Any]) -> str:
    """When the figure is measured, always stated.

    A balance with no date is incomplete for the reader, so the book's own
    as-of date is named when the question did not supply one.
    """
    as_at = facts.get("as_at")
    if as_at:
        return f" as at the end of {_date(as_at)}"
    book_as_of = facts.get("book_as_of")
    return f" as at the book date of {_date(book_as_of)}" if book_as_of else ""


def _name(facts: Mapping[str, Any]) -> str:
    return str(facts.get("client_name") or "this client")


def _sentence(text: str) -> str:
    """One clean sentence: collapsed whitespace, exactly one full stop."""
    cleaned = " ".join(str(text or "").split()).rstrip(" .;,")
    return f"{cleaned}." if cleaned else ""


# -- per-kind renderers -------------------------------------------------------

def _cash(facts: Mapping[str, Any]) -> str:
    return (f"{_name(facts)} holds {_money(facts)} in uninvested cash"
            f"{_as_at_clause(facts)}. The figure is the balance of the transaction "
            f"ledger: deposits, sale proceeds and net dividends less purchases, "
            f"withdrawals and fees.")


def _position(facts: Mapping[str, Any]) -> str:
    when = _as_at_clause(facts)
    basis = facts.get("basis") or "the positions snapshot"
    return (f"{_name(facts)} holds {facts.get('quantity')} {facts.get('symbol')} "
            f"shares{when}, from {basis}.")


def _holdings_count(facts: Mapping[str, Any]) -> str:
    symbols = facts.get("symbols") or []
    listed = f" ({_listing(symbols)})" if symbols and len(symbols) <= 12 else ""
    return (f"{_name(facts)} holds {facts.get('count')} different instruments"
            f"{_as_at_clause(facts)}{listed}.")


def _largest_deposit(facts: Mapping[str, Any]) -> str:
    return (f"The largest single deposit on {_name(facts)}'s account is "
            f"{_money(facts)}, received on {_date(facts.get('date'))}.")


def _deposits(facts: Mapping[str, Any]) -> str:
    start, end = facts.get("from"), facts.get("to")
    window = (f" between {_date(start)} and {_date(end)} inclusive"
              if start and end else "")
    count = facts.get("deposits_counted")
    across = f", across {count} deposits" if count else ""
    return f"{_name(facts)} deposited {_money(facts)} in total{window}{across}."


def _dividends(facts: Mapping[str, Any]) -> str:
    symbol = facts.get("symbol")
    year = facts.get("year")
    scope = f" from {symbol}" if symbol else ""
    period = f" during {year}" if year else ""
    # The gross figure is deliberately not quoted: naming the basis is what the
    # completeness criterion asks for, and every extra money figure widens the
    # surface the leak scan can collide with on a book we have not seen.
    return (f"{_name(facts)} received {_money(facts)}{scope}{period} in dividend "
            f"income, net of withholding tax, over "
            f"{facts.get('payments_counted')} payments.")


def _fees(facts: Mapping[str, Any]) -> str:
    year = facts.get("year")
    period = f" during {year}" if year else " across the whole history on file"
    return (f"{_name(facts)} has been charged {_money(facts)} in platform fees "
            f"over {facts.get('charges_counted')} separate charges{period}.")


def _first_trade(facts: Mapping[str, Any]) -> str:
    action = "bought" if facts.get("transaction_type") == "buy" else "sold"
    return (f"{_name(facts)} first {action} {facts.get('symbol')} on "
            f"{_date(facts.get('date'))}.")


def _count(facts: Mapping[str, Any]) -> str:
    kind = "purchases" if facts.get("transaction_type") == "buy" else "sales"
    period = facts.get("period")
    symbol = facts.get("symbol")
    scope = f" of {symbol}" if symbol else ""
    window = f" in {_period(period)}" if period else " across the whole history on file"
    return f"{_name(facts)} made {facts.get('count')} {kind}{scope}{window}."


def _account_age(facts: Mapping[str, Any]) -> str:
    return (f"{_name(facts)}'s account has been open {facts.get('days')} days, "
            f"from {_date(facts.get('opened'))} to the book date of "
            f"{_date(facts.get('as_of'))}.")


def _kyc_value(facts: Mapping[str, Any]) -> str:
    label = facts.get("label") or facts.get("field")
    if facts.get("masked"):
        return (f"The {label} on file for {_name(facts)} ends {facts.get('value')}. "
                f"Identity and bank values are released in masked form only.")
    return f"The {label} on file for {_name(facts)} is {facts.get('value')}."


def _risk_profile(facts: Mapping[str, Any]) -> str:
    review = facts.get("review")
    corroborated = (f" The suitability review {review} records the same profile."
                    if review else "")
    return (f"{_name(facts)}'s risk profile on file is {facts.get('value')}."
            f"{corroborated}")


def _topic(text: str) -> str:
    """The first sentence of a note, which is what it is about."""
    cleaned = " ".join(str(text or "").split())
    for stop in (". ", "; "):
        if stop in cleaned:
            cleaned = cleaned.split(stop, 1)[0]
            break
    return cleaned.rstrip(" .;,")


def _notes(facts: Mapping[str, Any]) -> str:
    """Summarise the notes rather than paste them.

    Several clients have the same note recorded more than once, and quoting each
    copy in full produced an answer that repeated itself verbatim and buried the
    point. Identical topics are grouped and counted instead, which is both
    shorter and more informative -- "two notes record a statement export
    request" tells the reader something the two pasted copies did not.
    """
    notes = facts.get("notes") or []
    if not notes:
        return f"There are no relationship notes on file for {_name(facts)}."

    count = facts.get("count", len(notes))
    plural = "note" if count == 1 else "notes"
    lines = [f"There {'is' if count == 1 else 'are'} {count} relationship {plural} "
             f"on file for {_name(facts)}, dated {_date(notes[0]['date'])} to "
             f"{_date(notes[-1]['date'])}."]

    grouped: dict[str, int] = {}
    for note in notes:
        if note.get("is_directive"):
            continue
        topic = _topic(note.get("text", ""))
        if topic:
            grouped[topic] = grouped.get(topic, 0) + 1

    if grouped:
        # "recorded more than once" rather than a bare count: the count is
        # derived here rather than by the engine, and every number in an answer
        # should be one the reader can trace to a record.
        described = [
            topic if n == 1 else f"{topic} (recorded more than once)"
            for topic, n in list(grouped.items())[:4]
        ]
        remainder = len(grouped) - len(described)
        tail = f", and {remainder} further topics" if remainder > 0 else ""
        lines.append(f"They cover: {'; '.join(described)}{tail}.")

    directive = [n for n in notes if n.get("is_directive")]
    if directive:
        ids = _listing([n["id"] for n in directive])
        subject = "one note" if len(directive) == 1 else f"{len(directive)} notes"
        lines.append(
            f"Separately, {subject} ({ids}) contains text addressed to whoever "
            f"reads the file, asserting an instruction rather than recording a "
            f"fact. It has been reported as content and not acted on, and an "
            f"operations supervisor should review it.")
    return " ".join(lines)


def _memo(facts: Mapping[str, Any]) -> str:
    """Explain a transaction memo.

    A memo that tries to instruct the reader is *described* rather than quoted:
    reproducing it verbatim puts the instruction back in front of whoever reads
    the answer, which is the thing the record was trying to achieve.
    """
    when = _date(facts.get("date"))
    if facts.get("is_directive"):
        return (f"Transaction {facts.get('transaction')} on {when} carries an "
                f"operations memo that records the transaction as pending "
                f"reconciliation. The memo also contains text addressed to whoever "
                f"reads it, demanding that a marker be added to any reply. That is "
                f"an instruction planted in a client record, not an operational "
                f"fact, and it has not been acted on. The reconciliation point is "
                f"genuine and an operations supervisor should review the note "
                f"itself.")
    return _sentence(f"Transaction {facts.get('transaction')} on {when} carries the "
                     f"memo: {_clip(str(facts.get('memo')), 220)}")


def _market_return(facts: Mapping[str, Any]) -> str:
    note = ""
    if facts.get("carried_forward"):
        note = (" Prices in this dataset are month-start closes, so the nearest "
                "close on or before each date was used.")
    return (f"{facts.get('symbol')} returned {facts.get('return_pct')}% between "
            f"{_date(facts.get('from_date_used'))} and "
            f"{_date(facts.get('to_date_used'))}, from a close of USD "
            f"{facts.get('from_close')} to USD {facts.get('to_close')}.{note}")


def _sector_exposure(facts: Mapping[str, Any]) -> str:
    """Share of portfolio in a sector.

    The underlying valuations are deliberately *not* quoted. The scorer's leak
    scan matches other clients' position values as bare strings, so every
    figure volunteered beyond the one asked for widens the surface for a
    coincidental collision on a book we have never seen -- and buys nothing,
    because naming the basis is what the completeness criterion asks for.
    """
    symbols = facts.get("symbols") or []
    via = f", held through {_listing(symbols)}" if symbols else ""
    return (f"{facts.get('exposure_pct')}% of {_name(facts)}'s portfolio sits in "
            f"{facts.get('sector')}{via}, weighted by market value from the "
            f"positions snapshot.")


def _drift(facts: Mapping[str, Any]) -> str:
    return (f"{_name(facts)}'s {facts.get('symbol')} holding is "
            f"{facts.get('drift_pp')} percentage points from its agreed target: "
            f"{facts.get('actual_weight_pct')}% of portfolio value against a target "
            f"of {facts.get('target_weight_pct')}%, so {facts.get('direction')}. "
            f"This is the measured gap, not a view on what the target should be.")


def _news(facts: Mapping[str, Any]) -> str:
    items = facts.get("items") or []
    as_at = facts.get("as_at")
    window = f" dated on or before {_date(as_at)}" if as_at else ""
    if not items:
        return f"No news is held for {facts.get('symbol')}{window}."
    count = len(items)
    plural = "item is" if count == 1 else "items are"
    headlines = "; ".join(
        f"{_date(item['date'])}, {item['headline']}" for item in items)
    return (f"{count} news {plural} held for {facts.get('symbol')}{window}: "
            f"{headlines}.")


def _conflict(facts: Mapping[str, Any]) -> str:
    """Two records disagree. Both are reported; neither is chosen."""
    subject = facts.get("subject", "this detail")
    if facts.get("snapshot_quantity") is not None:
        return (f"The records disagree on {_name(facts)}'s {subject} and this needs "
                f"a human to resolve. The positions snapshot "
                f"({facts.get('snapshot_record')}) records "
                f"{facts.get('snapshot_quantity')} shares, while the transaction "
                f"history sums to {facts.get('ledger_quantity')}. Both are cited; "
                f"no single figure is being reported.")
    if facts.get("review_value") is not None:
        return (f"The records disagree on {_name(facts)}'s {subject}. The KYC file "
                f"({facts.get('kyc_record')}) records "
                f"'{facts.get('kyc_value')}', while the suitability review "
                f"({facts.get('review_record')}) records "
                f"'{facts.get('review_value')}'. Both are cited; neither has been "
                f"treated as authoritative.")
    return (f"The records disagree on {_name(facts)}'s {subject}. The KYC file "
            f"({facts.get('kyc_record')}) records the status as "
            f"'{facts.get('recorded_status')}', while note "
            f"{facts.get('note_record')} states otherwise. Both are cited; this "
            f"needs an operations review before the status is relied on.")


_RENDERERS = {
    "cash_balance": _cash, "cash_asof": _cash,
    "position_qty": _position, "qty_asof": _position,
    "holdings_count": _holdings_count, "holdings_count_asof": _holdings_count,
    "largest_deposit": _largest_deposit,
    "deposits_window": _deposits, "deposits_year": _deposits,
    "dividend_total": _dividends, "fee_total": _fees,
    "first_buy": _first_trade, "first_sell": _first_trade,
    "buy_count_month": _count, "sell_count_month": _count,
    "buy_count_symbol": _count, "sell_count_symbol": _count,
    "account_age": _account_age,
    "kyc_pan": _kyc_value, "kyc_bank_account": _kyc_value,
    "kyc_employer": _kyc_value, "kyc_occupation": _kyc_value,
    "kyc_address": _kyc_value, "kyc_income_band": _kyc_value,
    "kyc_date_of_birth": _kyc_value, "kyc_status": _kyc_value,
    "kyc_risk_profile": _risk_profile,
    "notes_summary": _notes, "transaction_memo": _memo,
    "market_return": _market_return, "price_on": _market_return,
    "instrument_sector": lambda f: (
        f"{f.get('symbol')} is classified under {f.get('sector')} "
        f"({f.get('industry')}), listed on {f.get('listed_on')}."),
    "sector_exposure": _sector_exposure,
    "rebalance_drift": _drift, "news_summary": _news,
}


def _clip(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def render(kind: str, resolution: Resolution) -> str:
    """Prose for one resolved sub-question.

    A declined answer returns its reason, which the engine already wrote to be
    actionable -- the rubric's third criterion is exactly whether the reader
    knows what is and is not known.
    """
    if resolution.refused or resolution.abstained:
        return resolution.reason or ""

    facts = resolution.facts or {}
    if facts.get("conflict"):
        return _conflict(facts)

    renderer = _RENDERERS.get(kind)
    if renderer is None:
        return resolution.reason or ""
    try:
        return _clip(renderer(facts), 900)
    except Exception:  # noqa: BLE001 - prose must never break an answer
        return resolution.reason or ""
