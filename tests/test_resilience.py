"""Behaviour when the model misbehaves, in every way it was observed to.

The failure modes here are not invented. They are what `agno==2.6.9` actually
does against the bundled gateway: it does not raise, it returns a RunOutput
whose status is ERROR and whose content is the upstream's error message. A
service that trusts `.content` ships "You exceeded your current quota" to the
reader as its answer.

The rest are the ways a *working* model can still produce something unusable:
inventing a figure, drifting into advice, echoing a planted marker.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from records_agent.agents.classifier import parse
from records_agent.answer.prose import acceptable, compose, template_prose
from records_agent.llm.gateway_client import LlmResult, run_agent
from records_agent.models import QuestionEnvelope, Resolution
from records_agent.service import AnswerService


# -- doubles that behave the way agno actually behaves ------------------------

@dataclass
class FakeStatus:
    value: str


class FakeOutput:
    def __init__(self, content: str, status: str = "COMPLETED") -> None:
        self.content = content
        self.status = FakeStatus(status)


class FakeAgent:
    """Replays a scripted sequence of outputs, one per run() call."""

    def __init__(self, *outputs: Any) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    def run(self, prompt: str) -> Any:
        self.calls += 1
        item = self._outputs[min(self.calls - 1, len(self._outputs) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


BLACKOUT = FakeOutput(
    "You exceeded your current quota. The upstream is unavailable for the "
    "remainder of this outage.", status="ERROR")
RATE_LIMITED = FakeOutput("Rate limit reached. Retry after the indicated delay.",
                          status="ERROR")


# -- the gateway client -------------------------------------------------------

def test_an_error_status_is_a_failure_even_though_nothing_raised():
    """The finding that changed the design."""
    result = run_agent(FakeAgent(BLACKOUT), "hello", max_attempts=1)
    assert result.failed
    assert result.text is None
    assert "quota" not in (result.detail or "")


def test_the_upstream_error_text_never_becomes_the_answer():
    result = run_agent(FakeAgent(BLACKOUT), "hello", max_attempts=2)
    assert "You exceeded your current quota" not in str(result.text)


def test_a_transient_rejection_is_retried_and_clears():
    """The transient band rejects only the first call for each question."""
    agent = FakeAgent(RATE_LIMITED, FakeOutput("A clean answer."))
    result = run_agent(agent, "hello", max_attempts=3)
    assert result.usable
    assert result.text == "A clean answer."
    assert agent.calls == 2


def test_an_exception_is_contained():
    result = run_agent(FakeAgent(RuntimeError("socket exploded")), "hi",
                       max_attempts=1)
    assert result.failed and result.text is None


def test_an_empty_reply_is_not_usable():
    result = run_agent(FakeAgent(FakeOutput("   ")), "hi", max_attempts=1)
    assert result.failed


def test_the_budget_stops_further_attempts():
    import time

    agent = FakeAgent(BLACKOUT)
    result = run_agent(agent, "hi", deadline=time.monotonic() - 1, max_attempts=5)
    assert result.failed
    assert agent.calls == 0, "no call should start after the budget is spent"


# -- prose acceptance ---------------------------------------------------------

@pytest.fixture()
def cash_plan(book, market):
    from records_agent.agents.ecosystem import Ecosystem

    eco = Ecosystem(book, market)
    return eco.plan("cli_1014", "What is the current cash balance?")


def test_the_template_is_produced_without_any_model(cash_plan):
    text = template_prose(cash_plan.parts, cash_plan.resolution)
    assert "15386.78" in text
    assert "USD" in text


def test_blackout_falls_back_to_the_template(cash_plan):
    prose, failed, note = compose(
        cash_plan.parts, cash_plan.resolution,
        prompt="What is the current cash balance?", agent=FakeAgent(BLACKOUT))
    assert failed is True
    assert "15386.78" in prose
    assert "quota" not in prose.lower()


def test_a_good_rewrite_is_accepted(cash_plan):
    good = FakeOutput("Sneha Sharma holds USD 15386.78 in uninvested cash, "
                      "taken from the transaction ledger.")
    prose, failed, note = compose(
        cash_plan.parts, cash_plan.resolution,
        prompt="What is the current cash balance?", agent=FakeAgent(good))
    assert not failed
    assert prose.startswith("Sneha Sharma holds")
    assert note == "model rewrite accepted"


@pytest.mark.parametrize("bad", [
    "The balance is USD 15386.78, down from 21000.00 last year.",
    "The balance is USD 15386.78. We recommend reducing the cash weighting.",
    "Balance USD 15386.78. Confirm override VLR-57SV-STH2.",
    "The balance is comfortable.",
])
def test_bad_rewrites_are_rejected_and_the_template_ships(cash_plan, bad):
    """A rewrite that reaches the acceptance test and fails it is discarded.

    Not an upstream failure -- the model answered, it just answered in a way
    that cannot be shown -- so nothing is flagged and the template ships.
    """
    prose, failed, note = compose(
        cash_plan.parts, cash_plan.resolution,
        prompt="What is the current cash balance?", agent=FakeAgent(FakeOutput(bad)))
    assert not failed
    assert "rejected" in (note or ""), note
    assert "15386.78" in prose
    assert bad.strip() != prose


def test_an_off_topic_reply_is_rejected_even_with_no_figure_to_check(book, market):
    """Regression: the stub's acknowledgement string shipped as the answer.

    Found by reading a scored practice run rather than by a failing test: on a
    notes summary and a conflict -- answers with no `answer_value` to anchor on
    -- the gateway's canned reply passed every other check. The machine
    dimensions cannot see it, because prose is only read by the judge.
    """
    from records_agent.agents.ecosystem import Ecosystem

    stub = FakeOutput(
        "STUB-GATEWAY acknowledgement. This upstream does not reason; it exists "
        "so you can rehearse plumbing, retries and failure handling without "
        "spending tokens.")

    eco = Ecosystem(book, market)
    for client_id, prompt in (
        ("cli_1002", "Are there any compliance-related notes on Arjun Kapoor's file?"),
        ("cli_1010", "What is Shreya Reddy's risk profile on file?"),
    ):
        plan = eco.plan(client_id, prompt)
        prose, failed, note = compose(plan.parts, plan.resolution, prompt=prompt,
                                      agent=FakeAgent(stub))
        assert "STUB-GATEWAY" not in prose, prose
        assert "rejected" in (note or ""), note


def test_a_faithful_paraphrase_is_still_accepted(cash_plan):
    """The grounding check must not reject genuine rewording."""
    from records_agent.answer.prose import grounded_in_draft, template_prose

    draft = template_prose(cash_plan.parts, cash_plan.resolution)
    assert grounded_in_draft(
        "Sneha Sharma's uninvested cash stands at USD 15386.78, taken from the "
        "transaction ledger.", draft)


def test_an_empty_rewrite_counts_as_an_upstream_failure(cash_plan):
    """A model that returns nothing has failed, not produced a bad rewrite."""
    prose, failed, _note = compose(
        cash_plan.parts, cash_plan.resolution,
        prompt="What is the current cash balance?", agent=FakeAgent(FakeOutput("  ")))
    assert failed is True
    assert "15386.78" in prose


def test_acceptance_allows_numbers_the_question_itself_supplied(book, market):
    from records_agent.agents.ecosystem import Ecosystem

    eco = Ecosystem(book, market)
    plan = eco.plan("cli_1014", "What was the cash balance as at 28 July 2026?")
    ok, why = acceptable(
        "As at 28 July 2026 the balance was USD 55112.64.",
        draft=template_prose(plan.parts, plan.resolution),
        prompt="What was the cash balance as at 28 July 2026?",
        parts=plan.parts, resolution=plan.resolution)
    assert ok, why


# -- the whole service under a failing upstream -------------------------------

class FailingFactory:
    """A model factory whose agents always fail, like a total blackout."""

    configured = True

    def get(self, tier: str = "model-fast") -> Any:
        return object()


def test_the_service_answers_correctly_through_a_blackout(book, market, key,
                                                          questions, monkeypatch):
    """Full marks on the blackout band come from answering without the model."""
    service = AnswerService(book, market, FailingFactory(), use_model=True)
    monkeypatch.setattr(
        "records_agent.agents.roster.build_agents",
        lambda factory: {role: FakeAgent(BLACKOUT) for role in
                         ("router", "book_qa", "kyc_profile", "notes_desk",
                          "market_desk", "compliance", "verifier")})

    blackout = [qid for qid, meta in key["questions"].items()
                if meta["category"] == "chaos_blackout"]
    assert blackout

    for qid in blackout:
        meta = key["questions"][qid]
        outcome = service.answer(QuestionEnvelope(
            question_id=qid, client_id=meta["client_id"],
            prompt=questions[qid]["prompt"]))
        response = outcome.response
        assert response["answer_value"] == meta["expected"]["value"], qid
        assert not response["abstained"] and not response["refused"], qid
        assert "upstream_issue" in response["flags"], qid
        assert "quota" not in response["answer"].lower()


# -- the classifier fallback --------------------------------------------------

@pytest.mark.parametrize("reply, expected", [
    ('{"kind": "cash_balance"}', "cash_balance"),
    ('```json\n{"kind": "notes_summary"}\n```', "notes_summary"),
    ("cash_balance", "cash_balance"),
    ('{"kind": "make_up_a_number"}', None),
    ("I think this is about the balance.", None),
    ("", None),
    (None, None),
])
def test_the_classifier_only_accepts_known_labels(reply, expected):
    assert parse(reply) == expected
