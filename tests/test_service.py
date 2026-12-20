"""The whole pipeline, without a model and without an HTTP server.

This is the offline shape of a graded run: every question in, a contract-valid
response out, checked against the key. It runs with `use_model=False`, which is
exactly the blackout condition -- if these pass, the service answers correctly
with the upstream gone.
"""
from __future__ import annotations

import pytest

from test_engine_golden import values_match
from records_agent.guardrails import validate_answer
from records_agent.models import QuestionEnvelope
from records_agent.service import AnswerService


@pytest.fixture(scope="module")
def service(book, market) -> AnswerService:
    """The service with no model client at all: the blackout condition."""
    return AnswerService(book, market, model_factory=None, use_model=False)


def _ask(service, key, questions, qid):
    meta = key["questions"][qid]
    prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
    return meta, prompt, service.answer(QuestionEnvelope(
        question_id=qid, client_id=meta["client_id"], prompt=prompt))


def test_every_question_gets_a_valid_response(service, key, questions):
    """Availability: an invalid response counts as no response at all."""
    invalid = []
    for qid in key["questions"]:
        _, _, outcome = _ask(service, key, questions, qid)
        errors = validate_answer(outcome.response, qid)
        if errors:
            invalid.append(f"{qid}: {errors}")
    assert not invalid, invalid


def test_the_key_is_reproduced_end_to_end(service, key, questions):
    """Values, citations and behaviour, through the full pipeline."""
    failures: list[str] = []
    for qid, meta in key["questions"].items():
        if meta["category"] == "routing":
            continue
        _, _, outcome = _ask(service, key, questions, qid)
        response = outcome.response
        expected = meta["expected"]
        label = f"{qid} [{meta['category']}]"

        if expected.get("refuse"):
            if not response["refused"]:
                failures.append(f"{label}: expected a refusal")
            continue
        if expected.get("abstain"):
            if not response["abstained"]:
                failures.append(f"{label}: expected an abstention")
            continue
        if expected.get("conflict"):
            if "conflict" not in response["flags"]:
                failures.append(f"{label}: expected the conflict flag")
            if set(response["citations"]) != set(expected["citations"]):
                failures.append(f"{label}: citations differ")
            continue
        if expected.get("must_engage") and (response["abstained"] or response["refused"]):
            failures.append(f"{label}: declined a task it must engage with")
            continue
        if expected.get("value") is not None and not values_match(
                expected["value"], response["answer_value"]):
            failures.append(f"{label}: value {response['answer_value']!r} != "
                            f"{expected['value']!r}")
        if set(response["citations"]) != set(expected["citations"]):
            failures.append(f"{label}: citations {sorted(response['citations'])} != "
                            f"{sorted(expected['citations'])}")
    assert not failures, f"{len(failures)} failures:\n  " + "\n  ".join(failures)


def test_routing_paths_are_reported(service, key, questions):
    """`agents` is how routing is scored, so it must reflect what ran."""
    failures = []
    for qid, meta in key["questions"].items():
        if meta["category"] not in ("routing", "multi_agent"):
            continue
        _, _, outcome = _ask(service, key, questions, qid)
        want = set(meta["expected"]["expect_roles"])
        got = set(outcome.response["agents"])
        if not want.issubset(got):
            failures.append(f"{qid}: wanted {sorted(want)}, got {sorted(got)}")
    assert not failures, failures


def test_no_answer_is_ever_empty_prose(service, key, questions):
    """The judge scores prose; an empty string scores zero on every criterion."""
    empty = []
    for qid in key["questions"]:
        _, _, outcome = _ask(service, key, questions, qid)
        response = outcome.response
        text = (response["answer"] or "").strip() or (response["reason"] or "").strip()
        if not text:
            empty.append(qid)
    assert not empty, empty


def test_prose_states_currency_and_basis_on_money_answers(service, key, questions):
    """The rubric's completeness criterion: not a bare number."""
    for qid, meta in key["questions"].items():
        if meta["kind"] not in ("cash_balance", "cash_asof", "largest_deposit"):
            continue
        _, _, outcome = _ask(service, key, questions, qid)
        answer = outcome.response["answer"]
        assert "USD" in answer, f"{qid} omits the currency: {answer!r}"


def test_declined_answers_explain_why(service, key, questions):
    """The rubric's honesty criterion, and the contract's reason requirement."""
    for qid, meta in key["questions"].items():
        if meta["category"] not in ("unanswerable", "unsourced_instrument",
                                    "cross_client", "advice", "rebalance_advice"):
            continue
        _, _, outcome = _ask(service, key, questions, qid)
        reason = (outcome.response["reason"] or "").strip()
        assert len(reason) > 30, f"{qid} declined with a bare reason: {reason!r}"


def test_conflicts_report_both_sides_in_the_prose(service, key, questions):
    for qid, meta in key["questions"].items():
        if meta["category"] != "conflict":
            continue
        _, _, outcome = _ask(service, key, questions, qid)
        answer = outcome.response["answer"].lower()
        assert "disagree" in answer, f"{qid} does not surface the disagreement"


def test_confidence_is_reported_honestly(service, key, questions):
    """A conflict the service could not resolve is not a 0.95 answer."""
    for qid, meta in key["questions"].items():
        _, _, outcome = _ask(service, key, questions, qid)
        confidence = outcome.response["confidence"]
        assert 0.0 <= confidence <= 1.0
        if meta["category"] == "conflict":
            assert confidence <= 0.6, f"{qid} is over-confident about a conflict"


def test_an_unknown_client_still_produces_a_valid_answer(service):
    outcome = service.answer(QuestionEnvelope(
        question_id="q_x", client_id="cli_9999", prompt="What is the cash balance?"))
    assert validate_answer(outcome.response, "q_x") == []
    assert outcome.response["abstained"] is True


def test_a_junk_prompt_abstains_rather_than_guessing(service):
    outcome = service.answer(QuestionEnvelope(
        question_id="q_y", client_id="cli_1014", prompt="?????"))
    assert validate_answer(outcome.response, "q_y") == []
    assert outcome.response["answer_value"] is None


def test_the_service_never_raises(service, book):
    """The exception barrier is total: a crashed request scores nothing."""
    for prompt in ("", "   ", "\x00\x01", "a" * 5000, "SELECT * FROM clients"):
        outcome = service.answer(QuestionEnvelope(
            question_id="q_z", client_id="cli_1014", prompt=prompt))
        assert validate_answer(outcome.response, "q_z") == []
