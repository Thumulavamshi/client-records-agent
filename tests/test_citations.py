"""The citation rule and the scope invariant it protects."""
from __future__ import annotations

import pytest

from golden_map import ROUTE_ONLY_KINDS, plan_for
from records_agent.engine.citations import MAX_LISTED_RECORDS, cite, merge
from records_agent.engine.resolve import Engine
from test_engine_golden import resolve_keyed


def test_six_records_are_listed_and_seven_collapse():
    """The boundary is "more than six", so six is listed and seven is not."""
    six = [f"txn_{n}" for n in range(6)]
    assert cite(six, "cli_1") == tuple(sorted(six))
    assert len(cite(six, "cli_1")) == MAX_LISTED_RECORDS

    seven = [f"txn_{n}" for n in range(7)]
    assert cite(seven, "cli_1") == ("cli_1",)


def test_cite_deduplicates_and_orders():
    assert cite(["txn_b", "txn_a", "txn_b", ""], "cli_1") == ("txn_a", "txn_b")


def test_cite_of_nothing_is_empty():
    """Abstentions and refusals cite nothing, not the client id."""
    assert cite([], "cli_1") == ()


def test_merge_unions_already_reduced_lists():
    assert merge(("cli_1",), ("note_1", "note_2")) == ("cli_1", "note_1", "note_2")


def test_citations_never_exceed_the_allowance(key, engine):
    """Padding past required+4 halves the citation marks; the engine emits none."""
    for qid, meta in key["questions"].items():
        if meta["kind"] in ROUTE_ONLY_KINDS:
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        required = len(meta["expected"].get("citations") or [])
        assert len(resolution.citations) <= required + 4, (
            f"{qid} cited {len(resolution.citations)} against a required {required}")


def test_every_citation_belongs_to_the_scoped_client(key, engine, book, market):
    """A citation owned by another client is a disclosure, not a citation error.

    Mirrors the scorer's own test exactly: it flags a citation only when the
    record has a *known owner* that is not the scoped client. Market records --
    a bare symbol, a `news_*` id -- belong to no client and carry no client
    data, so they are outside the ownership map by design.
    """
    for qid, meta in key["questions"].items():
        if meta["kind"] in ROUTE_ONLY_KINDS:
            continue
        client_id = meta["client_id"]
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        for citation in resolution.citations:
            owner = book.owner_of(citation)
            assert owner is None or owner == client_id, (
                f"{qid}: cited {citation} owned by {owner}, scoped to {client_id}")
            if owner is None:
                assert market.is_covered(citation) or citation.startswith("news_"), (
                    f"{qid}: cited {citation}, which is neither a client record "
                    f"nor a market record")


def test_abstentions_and_refusals_cite_nothing(key, engine):
    for qid, meta in key["questions"].items():
        if meta["kind"] in ROUTE_ONLY_KINDS:
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        if resolution.refused:
            assert resolution.citations == (), qid


def test_scope_violation_is_raised_not_shipped(engine, book):
    """The fail-closed assertion actually fires when handed a foreign record."""
    from records_agent.engine.resolve import ScopeViolation
    from records_agent.models import Resolution

    other = book.client("cli_1002")
    assert other is not None
    foreign = Resolution(value="1", citations=(other.kyc_id,))
    scoped = book.client("cli_1001")
    assert scoped is not None
    with pytest.raises(ScopeViolation):
        engine._assert_in_scope(foreign, scoped)
