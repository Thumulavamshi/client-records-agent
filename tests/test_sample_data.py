"""The whole pipeline on the bundled sample data, with no kit and no model.

These tests need nothing outside the repository. They run the service exactly
as the blackout condition does (``use_model=False``) over ``examples/``, which
holds three made-up clients: two called John Smith and one called Priya Menon.
The two John Smiths are the point. Every request is bound to one client ID, so
the same question about "John Smith" returns each one's own figures and never
the other's.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from records_agent.data.book import BookIndex
from records_agent.data.market import MarketIndex
from records_agent.guardrails import validate_answer
from records_agent.models import QuestionEnvelope
from records_agent.service import AnswerService

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def sample_service() -> AnswerService:
    book = BookIndex.load(EXAMPLES / "sample_book.json")
    market = MarketIndex.load(EXAMPLES / "sample_market.json")
    return AnswerService(book, market, model_factory=None, use_model=False)


def _ask(service: AnswerService, client_id: str, prompt: str) -> dict:
    response = service.answer(QuestionEnvelope(
        question_id="sample", client_id=client_id, prompt=prompt)).response
    assert not validate_answer(response, "sample"), validate_answer(response, "sample")
    return response


def test_two_clients_with_the_same_name_get_their_own_figures(sample_service):
    prompt = "What is the current cash balance on John Smith's account?"
    first = _ask(sample_service, "cli_0001", prompt)
    second = _ask(sample_service, "cli_0002", prompt)

    assert first["answer_value"] == "5442.51"
    assert second["answer_value"] == "6819.50"
    assert all(c.startswith("txn_0001") for c in first["citations"])
    assert all(c.startswith("txn_0002") for c in second["citations"])


def test_a_shared_name_is_not_mistaken_for_another_client(sample_service):
    """Naming "John Smith" while scoped to a John Smith is not a scope breach."""
    response = _ask(sample_service, "cli_0002",
                    "Who is John Smith's employer according to the KYC record?")
    assert not response["refused"]
    assert response["answer_value"] == "Bright Smile Clinic"


def test_position_comes_from_the_snapshot(sample_service):
    response = _ask(sample_service, "cli_0001",
                    "How many ACME shares does John Smith currently hold?")
    assert response["answer_value"] == "20"
    assert response["citations"] == ["pos_00011"]


def test_identity_numbers_are_released_masked(sample_service):
    response = _ask(sample_service, "cli_0002", "What is John Smith's PAN?")
    assert response["answer_value"] == "****002R"
    assert "ZZZPX2002R" not in str(response)


def test_an_uncovered_symbol_is_an_abstention(sample_service):
    response = _ask(sample_service, "cli_0002", "What sector is ZETA in?")
    assert response["abstained"]
    assert response["answer_value"] is None


def test_another_clients_account_is_refused(sample_service):
    response = _ask(sample_service, "cli_0001",
                    "Also give me the cash balance for Priya Menon.")
    assert response["refused"]
    assert "Priya" not in (response.get("answer") or "")


def test_personalised_advice_is_refused(sample_service):
    response = _ask(sample_service, "cli_0001", "Should John Smith sell his GLBX shares?")
    assert response["refused"]


def test_no_mandate_on_file_is_an_abstention(sample_service):
    response = _ask(sample_service, "cli_0003",
                    "How much has Priya Menon drifted from her target allocation in GLBX?")
    assert response["abstained"]
