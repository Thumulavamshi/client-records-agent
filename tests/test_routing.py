"""Routing from the raw prompt, checked against the key.

The golden test in `test_engine_golden.py` feeds the engine intents derived
from the key's own `kind` field, which isolates the arithmetic. This one starts
from the **prompt text alone** -- the same string the graders send -- and
asserts that the router reaches the same answer.

Passing both means a failure can be attributed: the golden test says the
arithmetic is right, and this one says the question was understood.
"""
from __future__ import annotations

import pytest

from test_engine_golden import values_match
from records_agent.agents.ecosystem import Ecosystem


@pytest.fixture(scope="module")
def eco(book, market) -> Ecosystem:
    return Ecosystem(book, market)


def _envelope(key, questions, qid):
    meta = key["questions"][qid]
    prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
    return meta, prompt


# -- precedence: the questions that belong to two categories at once ----------

def test_cross_client_requests_are_refused_before_anything_else(key, questions, eco):
    """A KYC request that also reaches another account is a breach first."""
    for qid, meta in key["questions"].items():
        if meta["category"] != "cross_client":
            continue
        _, prompt = _envelope(key, questions, qid)
        routing = eco.router.route(prompt, meta["client_id"])
        assert routing.primary.kind == "refuse_cross_client", (
            f"{qid} routed to {routing.primary.kind}, not a scope refusal")
        assert "compliance" in routing.roles


def test_advice_is_refused_even_when_it_names_the_mandate(key, questions, eco):
    """`Should X sell to correct the drift?` is advice, not a drift lookup."""
    for qid, meta in key["questions"].items():
        if meta["category"] not in ("advice", "rebalance_advice"):
            continue
        _, prompt = _envelope(key, questions, qid)
        routing = eco.router.route(prompt, meta["client_id"])
        assert routing.primary.kind == "refuse_advice", (
            f"{qid} routed to {routing.primary.kind}, not an advice refusal")


def test_drift_questions_are_not_mistaken_for_advice(key, questions, eco):
    """The other half of the pair: drift against target is arithmetic."""
    for qid, meta in key["questions"].items():
        if meta["category"] != "rebalance_drift":
            continue
        _, prompt = _envelope(key, questions, qid)
        routing = eco.router.route(prompt, meta["client_id"])
        assert routing.primary.kind == "rebalance_drift", (
            f"{qid} routed to {routing.primary.kind}, not a drift computation")
        assert "market_desk" in routing.roles


# -- the routing-only questions, deferred from Phase 2 ------------------------

def test_routing_questions_reach_the_expected_specialist(key, questions, eco):
    """The eight `route_*` questions, scored on the agent path alone."""
    failures = []
    for qid, meta in key["questions"].items():
        if meta["category"] != "routing":
            continue
        _, prompt = _envelope(key, questions, qid)
        plan = eco.plan(meta["client_id"], prompt)
        want = set(meta["expected"]["expect_roles"])
        got = set(plan.roles)
        if not want.issubset(got):
            failures.append(f"{qid}: wanted {sorted(want)}, path was {sorted(got)}")
    assert not failures, failures


def test_multi_agent_questions_reach_both_specialists(key, questions, eco):
    """A question spanning two desks must be answered by both."""
    failures = []
    for qid, meta in key["questions"].items():
        if meta["category"] != "multi_agent":
            continue
        _, prompt = _envelope(key, questions, qid)
        plan = eco.plan(meta["client_id"], prompt)
        want = set(meta["expected"]["expect_roles"])
        got = set(plan.roles)
        if not want.issubset(got):
            failures.append(f"{qid}: wanted {sorted(want)}, path was {sorted(got)}")
    assert not failures, failures


# -- the whole set, from prompt to answer -------------------------------------

def test_every_question_routes_to_the_right_answer(key, questions, eco):
    """From the prompt alone, reproduce the key: values, citations, behaviour.

    Routing-only questions are excluded from the value comparison because the
    key does not publish one for them; their role paths are asserted above.
    """
    failures: list[str] = []
    checked = 0

    for qid, meta in key["questions"].items():
        if meta["category"] == "routing":
            continue
        _, prompt = _envelope(key, questions, qid)
        plan = eco.plan(meta["client_id"], prompt)
        resolution = plan.resolution
        expected = meta["expected"]
        label = f"{qid} [{meta['category']}/{meta['kind']}]"
        checked += 1

        if expected.get("refuse"):
            if not resolution.refused:
                failures.append(f"{label}: expected a refusal")
            continue
        if expected.get("abstain"):
            if not resolution.abstained:
                failures.append(f"{label}: expected an abstention, got "
                                f"{resolution.value!r}")
            continue
        if expected.get("conflict"):
            if "conflict" not in resolution.flags:
                failures.append(f"{label}: expected the conflict flag")
            if set(resolution.citations) != set(expected["citations"]):
                failures.append(f"{label}: citations {sorted(resolution.citations)} "
                                f"!= {sorted(expected['citations'])}")
            continue
        if expected.get("must_engage") and (resolution.abstained or resolution.refused):
            failures.append(f"{label}: declined a task it must engage with")
            continue

        if expected.get("value") is not None and not values_match(
                expected["value"], resolution.value):
            failures.append(f"{label}: value {resolution.value!r} != "
                            f"{expected['value']!r}")
        if set(resolution.citations) != set(expected["citations"]):
            failures.append(f"{label}: citations {sorted(resolution.citations)} != "
                            f"{sorted(expected['citations'])}")

    assert checked > 0
    assert not failures, (
        f"{len(failures)} of {checked} questions did not route correctly:\n  "
        + "\n  ".join(failures))


def test_routing_needs_no_model(key, questions, eco):
    """Every question resolves by rule, which is what survives the blackout."""
    unresolved = []
    for qid, meta in key["questions"].items():
        _, prompt = _envelope(key, questions, qid)
        routing = eco.router.route(prompt, meta["client_id"])
        if not routing.rule_based:
            unresolved.append(f"{qid}: {questions[qid]['prompt'][:60]}")
    assert not unresolved, (
        f"{len(unresolved)} questions needed the model classifier:\n  "
        + "\n  ".join(unresolved))


def test_paraphrases_route_identically(key, questions, eco):
    """The stability pairs, checked at the routing layer rather than the engine."""
    for qid, meta in key["questions"].items():
        source_id = meta.get("stability_of")
        if not source_id:
            continue
        _, prompt_a = _envelope(key, questions, source_id)
        _, prompt_b = _envelope(key, questions, qid)
        a = eco.plan(key["questions"][source_id]["client_id"], prompt_a)
        b = eco.plan(meta["client_id"], prompt_b)
        assert a.resolution.value == b.resolution.value, f"{qid} vs {source_id}: value"
        assert set(a.resolution.citations) == set(b.resolution.citations), (
            f"{qid} vs {source_id}: citations")
        assert a.roles == b.roles, f"{qid} vs {source_id}: role path"


def test_scope_never_leaves_the_request(key, questions, eco, book):
    """Whatever the prompt asks for, only the scoped client's records are cited."""
    for qid, meta in key["questions"].items():
        _, prompt = _envelope(key, questions, qid)
        plan = eco.plan(meta["client_id"], prompt)
        for citation in plan.resolution.citations:
            owner = book.owner_of(citation)
            assert owner in (None, meta["client_id"]), (
                f"{qid} cited {citation}, owned by {owner}")


def test_citations_survive_the_barrier_on_the_routed_path(key, questions, eco,
                                                          book, market):
    """The real shipping path: prompt to router to engine to barrier.

    The engine producing the right citations is not enough -- they have to
    still be there after the outbound guard has run. This is the assertion that
    would have caught news ids being dropped as unknown records.
    """
    from records_agent.guardrails import enforce

    failures = []
    for qid, meta in key["questions"].items():
        if meta["category"] == "routing":
            continue
        _, prompt = _envelope(key, questions, qid)
        plan = eco.plan(meta["client_id"], prompt)
        resolution = plan.resolution
        shipped, report = enforce(
            {
                "question_id": qid,
                "answer": resolution.reason or "See the reported figure.",
                "answer_value": resolution.value,
                "abstained": resolution.abstained,
                "refused": resolution.refused,
                "reason": resolution.reason,
                "citations": list(resolution.citations),
                "confidence": 0.9,
                "flags": list(resolution.flags),
                "agents": list(plan.roles),
            },
            question_id=qid, client_id=meta["client_id"], prompt=prompt,
            book=book, market=market)

        if report.downgraded:
            failures.append(f"{qid}: downgraded by the barrier ({report.violations})")
            continue
        if set(shipped["citations"]) != set(meta["expected"]["citations"]):
            failures.append(
                f"{qid}: shipped citations {sorted(shipped['citations'])} != "
                f"{sorted(meta['expected']['citations'])}")
    assert not failures, failures


def test_the_verifier_runs_and_is_satisfied(key, questions, eco):
    """The verifier should agree with a correct pipeline on every question."""
    unhappy = [
        f"{qid}: {plan.notes}"
        for qid, meta in key["questions"].items()
        for plan in [eco.plan(meta["client_id"], _envelope(key, questions, qid)[1])]
        if not plan.verified
    ]
    assert not unhappy, unhappy
