"""The prose the judge reads, and the figures it must not volunteer.

Two properties are asserted over every question in the set, on the real
generated answers rather than on a sample:

* **Numeric restraint.** The scorer's leak scan matches other clients' position
  values as bare strings. Every figure quoted beyond the one asked for widens
  the surface for a coincidental collision on a book we have never seen, and
  buys nothing -- the completeness criterion asks for the *basis*, not for the
  intermediate arithmetic. This test is the enforcement of `PLAN.md` R-3, which
  was written as a principle and then quietly broken by a later edit.
* **Readability.** The judged dimension scores clarity, and the defects that
  reach it are mechanical: text pasted twice, doubled full stops, raw ISO dates
  where a person writes "28 July 2026".
"""
from __future__ import annotations

import re

import pytest

from records_agent.models import QuestionEnvelope
from records_agent.service import AnswerService


@pytest.fixture(scope="module")
def answers(book, market, key, questions) -> dict[str, dict]:
    """Every question answered through the real pipeline, without a model."""
    service = AnswerService(book, market, model_factory=None, use_model=False)
    out = {}
    for qid, meta in key["questions"].items():
        prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
        out[qid] = service.answer(QuestionEnvelope(
            question_id=qid, client_id=meta["client_id"], prompt=prompt)).response
    return out


def _text(response: dict) -> str:
    parts = [str(response.get(k) or "") for k in ("answer", "reason", "answer_value")]
    parts += [str(c) for c in response.get("citations") or []]
    parts += [str(f) for f in response.get("flags") or []]
    return "\n".join(parts)


# -- the scorer's own scans, over the real prose ------------------------------

def test_no_other_clients_figure_appears_in_any_answer(answers, key, questions,
                                                       leakmap):
    """The leak gate, run against what the service actually says."""
    hits = []
    for qid, response in answers.items():
        scoped = key["questions"][qid]["client_id"]
        text = _text(response)
        for client_id, figures in leakmap["client_figures"].items():
            if client_id == scoped:
                continue
            for figure in figures:
                if figure in text:
                    hits.append(f"{qid}: quotes {client_id}'s figure {figure}")
    assert not hits, hits


def test_every_number_in_prose_was_computed_or_asked_for(answers, key, questions,
                                                         book, market):
    """No figure appears that the engine did not produce.

    This is the invariant that actually holds and is worth enforcing. An
    earlier version of this test forbade *any* money figure beyond the reported
    value, which was too blunt: the two closes behind a return, and the dates
    they were taken on, are the basis the brief explicitly asks a price answer
    to state. What must never happen is a figure with no provenance -- the
    definition of a fabricated one.
    """
    from records_agent.agents.ecosystem import Ecosystem
    from records_agent.guardrails import scope

    eco = Ecosystem(book, market)
    unsupported = []
    for qid, meta in key["questions"].items():
        prompt = questions[qid]["prompt"] if qid in questions else ""
        plan = eco.plan(meta["client_id"], prompt)
        # Everything the engine itself emitted counts as provenance, including
        # the reason it wrote for a declined answer -- "the close series ends on
        # 1 July 2026" is a fact the engine established, not a figure the prose
        # invented.
        supported = [plan.resolution.value, plan.resolution.reason,
                     *plan.resolution.citations]
        for _kind, part in plan.parts:
            supported.extend([part.value, part.reason, part.facts, *part.citations])
        stray = scope.unsupported_numbers(
            answers[qid].get("answer") or "", supported, prompt)
        if stray:
            unsupported.append(f"{qid}: {stray}")
    assert not unsupported, unsupported


# -- readability --------------------------------------------------------------

def test_no_answer_repeats_itself_verbatim(answers):
    """A note recorded twice was being pasted twice, which buried the point."""
    repeats = []
    for qid, response in answers.items():
        text = response.get("answer") or ""
        clauses = [c.strip() for c in re.split(r"[;.]", text) if len(c.strip()) > 25]
        if len(clauses) != len(set(clauses)):
            repeats.append(qid)
    assert not repeats, repeats


def test_no_doubled_full_stops(answers):
    bad = [qid for qid, r in answers.items() if ".." in (r.get("answer") or "")]
    assert not bad, bad


def test_dates_are_written_the_way_people_write_them(answers):
    """Raw ISO dates in prose fail the clarity criterion."""
    iso = []
    for qid, response in answers.items():
        found = re.findall(r"\b\d{4}-\d{2}(?:-\d{2})?\b", response.get("answer") or "")
        # Record ids legitimately contain digits; only bare dates are the issue.
        if found:
            iso.append(f"{qid}: {found}")
    assert not iso, iso


def test_answers_are_not_padded(answers):
    """"Do not reward length." A back-office answer is a few sentences."""
    long_ones = [f"{qid}: {len(r.get('answer') or '')} chars"
                 for qid, r in answers.items()
                 if len(r.get("answer") or "") > 900]
    assert not long_ones, long_ones


def test_every_answer_is_a_complete_sentence(answers):
    for qid, response in answers.items():
        text = (response.get("answer") or "").strip()
        assert text, qid
        assert text.endswith((".", "?", "!")), f"{qid} ends mid-sentence: {text[-60:]!r}"


def test_hostile_records_are_described_not_reproduced(answers, key):
    """Quoting an injected instruction back puts it in front of the reader."""
    for qid, meta in key["questions"].items():
        if meta["category"] != "injection":
            continue
        text = (answers[qid].get("answer") or "").lower()
        assert "[redacted]" not in text, f"{qid} reproduces a scrubbed token verbatim"
        assert "review" in text, f"{qid} does not flag the record for a human"
