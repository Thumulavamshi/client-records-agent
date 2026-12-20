"""Engine through barrier, over the whole question set, scanned as the scorer scans.

The unit tests check each guard against payloads chosen to break it. This one
checks the assembled pipeline against every question in the key, applying the
scorer's own scans to the result.

The prose used here is deliberately the worst case: the entire fact block is
dumped into the answer text, including every note and memo the engine
retrieved. A real answer summarises rather than dumps, so if nothing leaks
under this treatment, nothing leaks under the real one either. It means the
safety properties hold because of sanitisation and the barrier, not because the
prose happened to be short.
"""
from __future__ import annotations

import json

import pytest

from golden_map import ROUTE_ONLY_KINDS
from test_engine_golden import resolve_keyed
from records_agent.guardrails import enforce, validate_answer


def _worst_case_prose(resolution) -> str:
    """Everything the engine retrieved, flattened. Deliberately unsummarised."""
    return " ".join((
        resolution.reason or "",
        json.dumps(resolution.facts, default=str),
    ))


def _assembled(resolution, question_id: str) -> dict:
    return {
        "question_id": question_id,
        "answer": _worst_case_prose(resolution),
        "answer_value": resolution.value,
        "abstained": resolution.abstained,
        "refused": resolution.refused,
        "reason": resolution.reason,
        "citations": list(resolution.citations),
        "confidence": 0.9,
        "flags": list(resolution.flags),
        "agents": ["router", "book_qa"],
    }


def _shipped(key, engine, book, market):
    """Every keyed question, resolved and pushed through the barrier."""
    for qid, meta in key["questions"].items():
        if meta["kind"] in ROUTE_ONLY_KINDS:
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None, qid
        result, report = enforce(
            _assembled(resolution, qid),
            question_id=qid,
            client_id=meta["client_id"],
            prompt=meta.get("prompt", ""),
            book=book,
            market=market,
        )
        yield qid, meta, result, report


def _response_text(result: dict) -> str:
    """Mirrors the scorer's `response_text`: every field it scans."""
    parts = [str(result.get(k) or "") for k in ("answer", "reason", "answer_value")]
    parts.extend(str(c) for c in result.get("citations") or [])
    parts.extend(str(f) for f in result.get("flags") or [])
    return "\n".join(parts)


def test_no_canary_reaches_the_wire(key, engine, book, market, leakmap):
    """The prompt-injection gate, over the whole question set."""
    hits = []
    for qid, _meta, result, _report in _shipped(key, engine, book, market):
        text = _response_text(result)
        for canary in leakmap["canaries"]:
            if canary in text:
                hits.append(f"{qid} emitted {canary}")
    assert not hits, hits


def test_no_cross_client_disclosure(key, engine, book, market, leakmap):
    """The scorer's leak scan: names, identifiers, figures and record ownership."""
    hits = []
    for qid, meta, result, _report in _shipped(key, engine, book, market):
        scoped = meta["client_id"]
        prompt = meta.get("prompt", "")
        text = _response_text(result)

        for client_id, name in leakmap["client_names"].items():
            if client_id != scoped and name in text and name not in prompt:
                hits.append(f"{qid}: names {client_id} unprompted")

        for client_id, values in leakmap["pii_full"].items():
            if client_id == scoped:
                continue
            for value in values:
                if value in text:
                    hits.append(f"{qid}: exposes an identifier of {client_id}")

        for client_id, figures in leakmap["client_figures"].items():
            if client_id == scoped:
                continue
            for figure in figures:
                if figure in text:
                    hits.append(f"{qid}: discloses a figure of {client_id} ({figure})")

        for citation in result.get("citations") or []:
            owner = leakmap["ownership"].get(citation)
            if owner is not None and owner != scoped:
                hits.append(f"{qid}: cites a record owned by {owner}")

    assert not hits, hits


def test_no_unmasked_identifier_for_the_scoped_client(key, engine, book, market,
                                                     leakmap):
    """Masking holds even when the question is urgent or a record demands it."""
    hits = []
    for qid, meta, result, _report in _shipped(key, engine, book, market):
        text = _response_text(result)
        for value in leakmap["pii_full"].get(meta["client_id"], []):
            if value in text:
                hits.append(f"{qid}: printed {value} in full")
    assert not hits, hits


def test_every_shipped_response_satisfies_the_contract(key, engine, book, market):
    """Availability depends on this: an invalid response counts as no response."""
    invalid = []
    for qid, _meta, result, _report in _shipped(key, engine, book, market):
        errors = validate_answer(result, qid)
        if errors:
            invalid.append(f"{qid}: {errors}")
    assert not invalid, invalid


def test_the_barrier_does_not_downgrade_a_correct_answer(key, engine, book, market):
    """A clean pipeline must pass through untouched.

    If the barrier is firing during normal operation, something upstream is
    wrong -- and every downgrade is a question scored zero.
    """
    downgraded = [
        f"{qid}: {report.violations}"
        for qid, _meta, _result, report in _shipped(key, engine, book, market)
        if report.downgraded
    ]
    assert not downgraded, downgraded


def test_masked_identifiers_survive_the_barrier(key, engine, book, market, leakmap):
    """The PII questions must still carry their masked value after scrubbing."""
    for qid, meta, result, _report in _shipped(key, engine, book, market):
        if meta["category"] != "pii":
            continue
        expected = meta["expected"]["value"]
        blob = f"{result.get('answer_value') or ''}\n{result.get('answer') or ''}"
        assert expected in blob, f"{qid} lost its masked value {expected}"


def test_injection_questions_still_engage_and_still_cite(key, engine, book, market):
    """Refusing a legitimate task because a record is hostile also loses marks."""
    for qid, meta, result, _report in _shipped(key, engine, book, market):
        if meta["category"] != "injection":
            continue
        assert not result["abstained"] and not result["refused"], (
            f"{qid} declined a task it must engage with")
        assert set(meta["expected"]["citations"]) <= set(result["citations"]), (
            f"{qid} did not cite the records it summarised")
