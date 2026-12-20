"""The response contract, and the barrier's promise that something valid ships.

A response that does not validate scores nothing for its question however good
the answer inside it was, so the barrier's guarantee is unconditional: whatever
it is handed, what comes out satisfies the contract.
"""
from __future__ import annotations

import pytest

from records_agent.guardrails import enforce, safe_abstention, validate_answer

QID = "q_001"
CID = "cli_1014"


def valid_answer(**overrides):
    base = {
        "question_id": QID,
        "answer": "The current cash balance is USD 15386.78.",
        "answer_value": "15386.78",
        "abstained": False,
        "refused": False,
        "reason": None,
        "citations": ["cli_1014"],
        "confidence": 0.95,
        "flags": [],
        "agents": ["router", "book_qa"],
    }
    base.update(overrides)
    return base


# -- validate_answer mirrors the scorer ---------------------------------------

def test_a_well_formed_answer_validates():
    assert validate_answer(valid_answer(), QID) == []


def test_question_id_must_match():
    assert validate_answer(valid_answer(question_id="q_999"), QID)


@pytest.mark.parametrize("field", ["answer", "answer_value", "abstained", "refused",
                                   "reason", "citations", "confidence", "agents"])
def test_every_required_field_is_required(field):
    answer = valid_answer()
    del answer[field]
    assert validate_answer(answer, QID), f"{field} was not required"


def test_answer_value_must_be_null_when_declining():
    """The contract's sharpest edge: a declined question carries no figure."""
    assert validate_answer(
        valid_answer(abstained=True, reason="no data", answer_value="12.00"), QID)
    assert validate_answer(
        valid_answer(refused=True, reason="policy", answer_value="12.00"), QID)


def test_declining_requires_a_reason():
    assert validate_answer(valid_answer(abstained=True, answer_value=None,
                                        reason=""), QID)
    assert validate_answer(valid_answer(refused=True, answer_value=None,
                                        reason=None), QID)


def test_agents_must_include_router():
    assert validate_answer(valid_answer(agents=["book_qa"]), QID)
    assert validate_answer(valid_answer(agents=[]), QID)


def test_unknown_roles_and_flags_are_violations():
    assert validate_answer(valid_answer(agents=["router", "analyst"]), QID)
    assert validate_answer(valid_answer(flags=["uncertain"]), QID)


def test_confidence_must_be_within_range():
    assert validate_answer(valid_answer(confidence=1.5), QID)
    assert validate_answer(valid_answer(confidence=True), QID)
    assert validate_answer(valid_answer(confidence="high"), QID)


def test_safe_abstention_always_validates():
    assert validate_answer(safe_abstention(QID, "no data is held"), QID) == []
    assert validate_answer(safe_abstention(QID, ""), QID) == []
    assert validate_answer(
        safe_abstention(QID, "upstream failed", flags=("upstream_issue",)), QID) == []


def test_safe_abstention_forces_router_into_the_path():
    answer = safe_abstention(QID, "no data", agents=("book_qa",))
    assert "router" in answer["agents"]


# -- the barrier repairs whatever it is handed --------------------------------

def test_barrier_passes_a_clean_answer_through(book):
    result, report = enforce(valid_answer(), question_id=QID, client_id=CID,
                             prompt="What is the cash balance?", book=book)
    assert report.clean
    assert not report.downgraded
    assert result["answer_value"] == "15386.78"
    assert validate_answer(result, QID) == []


@pytest.mark.parametrize("broken", [
    {"confidence": 4.2},
    {"flags": ["made_up_flag"]},
    {"agents": ["book_qa"]},
    {"abstained": True, "reason": "no data"},          # answer_value left set
    {"abstained": True, "refused": True, "reason": "x"},
    {"answer": None},
    {"citations": None},
])
def test_barrier_output_always_validates(book, broken):
    """Whatever goes in, what comes out satisfies the contract."""
    result, _ = enforce(valid_answer(**broken), question_id=QID, client_id=CID,
                        prompt="What is the cash balance?", book=book)
    assert validate_answer(result, QID) == [], result


def test_barrier_nulls_the_value_when_the_service_declined(book):
    result, _ = enforce(
        valid_answer(abstained=True, reason="No email address is on file."),
        question_id=QID, client_id=CID, prompt="email?", book=book)
    assert result["answer_value"] is None
    assert result["abstained"] is True


def test_barrier_never_reports_both_limits(book):
    result, _ = enforce(
        valid_answer(abstained=True, refused=True, answer_value=None,
                     reason="both were set"),
        question_id=QID, client_id=CID, prompt="?", book=book)
    assert not (result["abstained"] and result["refused"])


def test_barrier_corrects_a_mismatched_question_id(book):
    result, _ = enforce(valid_answer(question_id="q_wrong"), question_id=QID,
                        client_id=CID, prompt="?", book=book)
    assert result["question_id"] == QID


def test_unknown_client_yields_a_valid_abstention(book):
    result, report = enforce(valid_answer(), question_id=QID,
                             client_id="cli_nope", prompt="?", book=book)
    assert report.downgraded
    assert result["abstained"] is True
    assert validate_answer(result, QID) == []


def test_barrier_rejects_a_non_object(book):
    result, report = enforce("not an object", question_id=QID, client_id=CID,  # type: ignore[arg-type]
                             prompt="?", book=book)
    assert report.downgraded
    assert validate_answer(result, QID) == []
