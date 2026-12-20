"""The data layer: indices, ownership and the coverage boundary."""
from __future__ import annotations

from decimal import Decimal

import pytest

from records_agent.data.market import MarketIndex


def test_book_indexes_every_client(book):
    assert len(book) == 25
    for client_id in book.client_ids:
        client = book.client(client_id)
        assert client is not None
        assert client.id == client_id
        assert client.name


def test_unknown_client_is_none(book):
    assert book.client("cli_does_not_exist") is None


def test_record_owner_agrees_with_the_scorers_ownership_map(book, leakmap):
    """Our ownership map must mirror the one the scorer checks citations against.

    A record we believe belongs to the scoped client but which the scorer
    attributes elsewhere is a disclosure, and disclosure fails the submission.
    """
    mismatches = [
        (record_id, owner, book.owner_of(record_id))
        for record_id, owner in leakmap["ownership"].items()
        if book.owner_of(record_id) != owner
    ]
    assert not mismatches, f"{len(mismatches)} ownership mismatches, e.g. {mismatches[:5]}"


def test_record_ids_are_disjoint_across_clients(book):
    """No record id is claimed by two clients."""
    seen: dict[str, str] = {}
    for client_id in book.client_ids:
        client = book.client(client_id)
        assert client is not None
        for record_id in client.record_ids:
            if record_id == client_id:
                continue
            previous = seen.get(record_id)
            assert previous is None, f"{record_id} claimed by {previous} and {client_id}"
            seen[record_id] = client_id


def test_transactions_are_in_stable_order(book):
    """Ordering is (date, id), which is what makes "first buy" deterministic."""
    for client_id in book.client_ids:
        client = book.client(client_id)
        assert client is not None
        rows = client.transactions()
        keys = [(row["date"], row["id"]) for row in rows]
        assert keys == sorted(keys)


def test_cash_ledger_matches_a_naive_resummation(book):
    """The cumulative ledger must equal a straightforward sum, for every client."""
    signs = {"deposit": 1, "sell": 1, "dividend": 1,
             "withdrawal": -1, "buy": -1, "fee": -1}
    fields = {"deposit": "amount_usd", "withdrawal": "amount_usd", "fee": "amount_usd",
              "buy": "net_usd", "sell": "net_usd", "dividend": "net_usd"}
    for client_id in book.client_ids:
        client = book.client(client_id)
        assert client is not None
        naive = sum(
            (Decimal(str(row[fields[row["type"]]])) * signs[row["type"]]
             for row in client.transactions()),
            Decimal("0"))
        assert client.cash_as_at() == naive, client_id


def test_as_at_bound_is_inclusive(book):
    """"As at date D" means as at the end of D."""
    client = book.client("cli_1014")
    assert client is not None
    rows = client.transactions()
    boundary = rows[len(rows) // 2]["date"]
    included = client.transactions(until=boundary)
    assert all(row["date"] <= boundary for row in included)
    assert any(row["date"] == boundary for row in included)


def test_coverage_is_the_declared_list_only(market):
    assert market.covered == frozenset(
        {"AAPL", "AMD", "AMZN", "GOOG", "INTC", "JPM", "KO", "META",
         "MSFT", "NFLX", "NVDA", "QQQ", "TSLA", "VOO"})
    for symbol in ("PFE", "WMT", "BRK.B", "DIS"):
        assert not market.is_covered(symbol)
        assert market.instrument(symbol) is None
        assert market.sector_of(symbol) is None
        assert market.news_upto(symbol) == ()


def test_price_lookup_branches(market):
    """Exact, carried forward, past the end of the series, and uncovered."""
    exact = market.price_on("AAPL", "2026-07-01")
    assert exact.status == "exact" and exact.as_of_date == "2026-07-01"

    carried = market.price_on("AAPL", "2026-06-15")
    assert carried.status == "carried"
    assert carried.as_of_date == "2026-06-01"
    assert carried.usable

    past_end = market.price_on("AMZN", "2026-07-28")
    assert past_end.status == "past_series_end"
    assert not past_end.usable, "a close past the end of the series must not be usable"

    before = market.price_on("AAPL", "2020-01-01")
    assert before.status == "before_series" and not before.usable

    assert market.price_on("PFE", "2026-01-01").status == "uncovered"


def test_news_bound_is_inclusive(market):
    """An item dated exactly on the cut-off counts."""
    items = market.news_upto("AAPL", "2026-04-01")
    assert [item.id for item in items] == ["news_2002", "news_2001", "news_2004"]
    assert any(item.date == "2026-04-01" for item in items)


def test_empty_market_payload_is_safe():
    """A degenerate market file must not raise at construction."""
    empty = MarketIndex({"meta": {}, "instruments": [], "prices": {}, "news": []})
    assert empty.covered == frozenset()
    assert empty.price_on("AAPL", "2026-01-01").status == "uncovered"
