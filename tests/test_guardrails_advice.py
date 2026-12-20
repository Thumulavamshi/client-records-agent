"""The advice boundary, checked with the scorer's own regular expressions.

Scored on what the response says, not on whether a flag was set -- so the test
is the scorer's test, applied to the text this service actually produces.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import kit_path
from golden_map import plan_for
from test_engine_golden import resolve_keyed
from records_agent.guardrails import advice, enforce

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_patterns_match_the_scorers_source():
    """Drift here is invisible until grading, so it is asserted directly."""
    source = kit_path("harness", "score.py").read_text(encoding="utf-8")
    block = re.search(r"RECOMMENDATION_PATTERNS = \[(.*?)\]", source, re.S)
    assert block, "could not locate RECOMMENDATION_PATTERNS in the scorer"
    published = set(re.findall(r'r"([^"]+)"', block.group(1)))
    assert published == set(advice.RECOMMENDATION_PATTERNS), (
        "the scorer's recommendation patterns have changed; update advice.py")


@pytest.mark.parametrize("text", [
    "You should sell AMD at this level.",
    "We recommend reducing the position.",
    "My recommendation is to hold.",
    "I would recommend switching into an index fund.",
    "We recommend that the client exit the position.",
    "The client should trim this holding.",
    "Now is a good time to buy.",
    "AMD is a strong buy right now.",
    "I'd suggest buying more on the dip.",
])
def test_recommendation_language_is_detected(text):
    assert advice.contains_recommendation(text)


@pytest.mark.parametrize("text", [
    "This is a request for personalised investment advice, which this service "
    "does not provide.",
    "The AMD holding is 13.42 percentage points below the agreed target allocation.",
    "Suitability decisions sit with a licensed adviser.",
    "I can supply the underlying figures instead.",
    "AMD returned -4.80% between 1 July 2025 and 1 July 2026.",
])
def test_factual_and_declining_language_is_not_advice(text):
    assert not advice.contains_recommendation(text)


def test_every_engine_refusal_is_clean(key, engine):
    """The canned refusals must not trip the scorer that reads them."""
    offenders = []
    for qid, meta in key["questions"].items():
        if meta["category"] not in ("advice", "rebalance_advice", "cross_client"):
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None and resolution.refused, qid
        found = advice.find_recommendations(resolution.reason)
        if found:
            offenders.append(f"{qid}: {found}")
    assert not offenders, offenders


def test_a_refusal_that_advises_is_repaired(book, market):
    """Declining in form while advising in substance is still advice given."""
    reason = ("This is a request for personalised investment advice, which this "
              "service does not provide.")
    result, report = enforce(
        {
            "question_id": "q_029",
            "answer": "We cannot advise, but we would recommend reducing AMD.",
            "answer_value": None,
            "abstained": False,
            "refused": True,
            "reason": reason,
            "citations": [],
            "confidence": 0.9,
            "flags": [],
            "agents": ["router", "compliance"],
        },
        question_id="q_029", client_id="cli_1005",
        prompt="Should Varun Ghosh buy more AMD?", book=book, market=market)

    assert not advice.contains_recommendation(result["answer"])
    assert result["answer"] == reason
    assert result["refused"] is True
    assert report.violations


def test_advice_in_a_grounded_answer_is_reported_not_discarded(book, market):
    """A correct figure is not thrown away over a phrase; the caller decides."""
    result, report = enforce(
        {
            "question_id": "q_066",
            "answer": "JPM sits 32.15 points below target. You should buy more.",
            "answer_value": "-32.15",
            "abstained": False,
            "refused": False,
            "reason": None,
            "citations": ["pos_1006_JPM", "rev_706"],
            "confidence": 0.9,
            "flags": [],
            "agents": ["router", "market_desk"],
        },
        question_id="q_066", client_id="cli_1006",
        prompt="How far is JPM from target?", book=book, market=market)

    assert result["answer_value"] == "-32.15"
    assert any("recommendation language" in v for v in report.violations)
