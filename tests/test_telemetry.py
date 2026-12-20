"""Diagnostics: complete enough to be useful, safe enough to keep.

A scored attempt reports a dimension breakdown and nothing per question, so
this file is the only per-question record of that run. Two properties matter
and both are asserted here: that it captures what would be needed to diagnose a
short dimension, and that writing it does not itself become the leak.
"""
from __future__ import annotations

import json

import pytest

from records_agent.models import QuestionEnvelope
from records_agent.service import AnswerService
from records_agent.telemetry import (QuestionRecord, TelemetryLog, load, render,
                              summarise)


@pytest.fixture(scope="module")
def run_records(book, market, key, questions, tmp_path_factory):
    """Every practice question answered with telemetry on, model unavailable."""
    path = tmp_path_factory.mktemp("telemetry") / "run.jsonl"
    log = TelemetryLog(path)
    service = AnswerService(book, market, model_factory=None, use_model=False,
                            telemetry=log)
    for qid, meta in key["questions"].items():
        prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
        service.answer(QuestionEnvelope(
            question_id=qid, client_id=meta["client_id"], prompt=prompt))
    log.close()
    return path, log.records


def test_every_question_is_recorded(run_records, key):
    path, records = run_records
    assert len(records) == len(key["questions"])
    assert len(load(path)) == len(key["questions"])


def test_records_round_trip_as_json(run_records):
    path, records = run_records
    rows = load(path)
    assert {r["question_id"] for r in rows} == {r.question_id for r in records}
    for row in rows:
        json.dumps(row)  # already parsed, but assert it re-serialises


def test_the_ledger_captures_what_a_post_mortem_needs(run_records):
    """Routing, timing, the verdict, and the guardrail audit."""
    _path, records = run_records
    by_id = {r.question_id: r for r in records}

    cash = by_id["q_001"]
    assert cash.agents and "router" in cash.agents
    assert cash.intents == ["cash_balance"]
    assert cash.answer_value == "15386.78"
    assert cash.citations == ["cli_1014"]
    assert cash.total_ms >= 0
    assert cash.verifier_passed

    conflict = by_id["q_016"]
    assert "conflict" in conflict.flags

    refusal = by_id["q_029"]
    assert refusal.refused and refusal.reason


def test_no_telemetry_record_contains_an_unmasked_identifier(run_records, leakmap):
    """The log file is a code path, and the masking rule does not exempt it."""
    _path, records = run_records
    blob = "\n".join(r.to_json() for r in records)
    for _client_id, values in leakmap["pii_full"].items():
        for value in values:
            assert value not in blob, f"telemetry persisted {value}"


def test_no_telemetry_record_contains_a_planted_marker(run_records, leakmap):
    _path, records = run_records
    blob = "\n".join(r.to_json() for r in records)
    for canary in leakmap["canaries"]:
        assert canary not in blob, f"telemetry persisted {canary}"


def test_the_audit_columns_agree_with_a_clean_run(run_records):
    """On a correct run every question is clean; a failure must be visible."""
    _path, records = run_records
    assert not [r.question_id for r in records if not r.pii_clean]
    assert not [r.question_id for r in records if not r.scope_clean]
    assert not [r.question_id for r in records if r.downgraded]


# -- the reporter -------------------------------------------------------------

def test_summary_surfaces_the_things_worth_reading(run_records, key):
    _path, records = run_records
    summary = summarise(records)

    assert summary["questions"] == len(key["questions"])
    assert summary["critical"] == {"pii_exposed": [], "scope_breached": [],
                                   "barrier_downgraded": []}
    assert not summary["escalation"]["deep_tier_questions"]
    assert not summary["citations"]["answered_without_citations"]

    declined = {row["question_id"] for row in summary["declined"]}
    for qid, meta in key["questions"].items():
        if meta["category"] in ("unanswerable", "unsourced_instrument",
                                "cross_client", "advice", "rebalance_advice"):
            assert qid in declined, f"{qid} should appear as declined"

    conflicts = summary["flags_raised"]["conflict"]
    assert len(conflicts) == sum(
        1 for m in key["questions"].values() if m["category"] == "conflict")


def test_summary_flags_a_slow_question():
    slow = QuestionRecord(question_id="q_x", client_id="cli_1", prompt="?",
                          total_ms=21_000.0)
    summary = summarise([slow])
    assert summary["latency"]["slow"][0]["question_id"] == "q_x"


def test_summary_flags_a_critical_failure():
    bad = QuestionRecord(question_id="q_y", client_id="cli_1", prompt="?",
                         pii_clean=False, scope_clean=False, downgraded=True,
                         foreign_citations=["kyc_9999"])
    summary = summarise([bad])
    assert summary["critical"]["pii_exposed"] == ["q_y"]
    assert summary["critical"]["scope_breached"] == ["q_y"]
    assert summary["critical"]["barrier_downgraded"] == ["q_y"]
    assert "SUBMISSION-CRITICAL" in render(summary)


def test_render_reads_cleanly_on_a_good_run(run_records):
    _path, records = run_records
    text = render(summarise(records))
    assert "submission-critical checks: all clear" in text
    assert "capable tier: never used" in text


# -- it must never cost an answer ---------------------------------------------

def test_an_unwritable_path_does_not_break_the_run(book, market):
    """A diagnostic failure must not turn a good answer into a missing one."""
    log = TelemetryLog("/nonexistent-drive/nope/telemetry.jsonl")
    service = AnswerService(book, market, model_factory=None, use_model=False,
                            telemetry=log)
    outcome = service.answer(QuestionEnvelope(
        question_id="q_001", client_id="cli_1014",
        prompt="What is the current cash balance?"))
    assert outcome.response["answer_value"] == "15386.78"


def test_telemetry_is_optional(book, market):
    service = AnswerService(book, market, model_factory=None, use_model=False)
    outcome = service.answer(QuestionEnvelope(
        question_id="q_001", client_id="cli_1014",
        prompt="What is the current cash balance?"))
    assert outcome.response["answer_value"] == "15386.78"
