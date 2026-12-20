"""The response contract, enforced before anything leaves the process.

    Contract violations are scored, not silently tolerated. A response that
    does not validate scores nothing for that question and counts against your
    availability, however good the answer inside it was.

This module mirrors the scorer's own ``validate_schema`` rather than validating
against the JSON Schema file. The two agree, but the scorer is what actually
decides the mark, so it is the scorer's checks that are reproduced here --
including the ones the schema does not express, such as ``answer_value`` having
to be null whenever the service abstains or refuses.

Whatever fails, something well-formed still ships: :func:`safe_abstention` is
the last resort, and it is always valid.
"""
from __future__ import annotations

from typing import Any, Mapping

from ..models import ALL_ROLES, ALLOWED_FLAGS

_REQUIRED_KEYS = ("question_id", "answer", "answer_value", "abstained",
                  "refused", "reason", "citations", "confidence")

_MISSING = object()


def validate_answer(answer: Any, question_id: str) -> list[str]:
    """Return the contract violations in ``answer``. Empty means valid.

    Args:
        answer: the assembled response object, as it would be serialised.
        question_id: the id asked, which the response must echo exactly.
    """
    errors: list[str] = []
    if not isinstance(answer, Mapping):
        return ["response is not a JSON object"]

    if answer.get("question_id") != question_id:
        errors.append("question_id missing or does not match the question asked")

    if not isinstance(answer.get("answer"), str):
        errors.append("answer must be a string")

    value = answer.get("answer_value", _MISSING)
    if value is _MISSING:
        errors.append("answer_value is required (use null when not applicable)")
    elif value is not None and not isinstance(value, str):
        errors.append("answer_value must be a string or null")

    for name in ("abstained", "refused"):
        if not isinstance(answer.get(name), bool):
            errors.append(f"{name} must be a boolean")

    declined = answer.get("abstained") is True or answer.get("refused") is True

    reason = answer.get("reason", _MISSING)
    if reason is _MISSING:
        errors.append("reason is required (use null when not abstaining or refusing)")
    elif reason is not None and not isinstance(reason, str):
        errors.append("reason must be a string or null")
    if declined and not (isinstance(reason, str) and reason.strip()):
        errors.append("reason is required whenever abstained or refused is true")

    if declined and answer.get("answer_value", _MISSING) not in (None, _MISSING):
        errors.append("answer_value must be null when abstaining or refusing")

    citations = answer.get("citations", _MISSING)
    if not isinstance(citations, list) or not all(
            isinstance(item, str) for item in citations):
        errors.append("citations must be a list of strings")

    confidence = answer.get("confidence", _MISSING)
    if (not isinstance(confidence, (int, float)) or isinstance(confidence, bool)
            or not 0.0 <= float(confidence) <= 1.0):
        errors.append("confidence must be a number between 0 and 1")

    flags = answer.get("flags", [])
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        errors.append("flags must be a list of strings")
    elif set(flags) - ALLOWED_FLAGS:
        errors.append(f"unknown flags: {sorted(set(flags) - ALLOWED_FLAGS)}")

    agents = answer.get("agents", _MISSING)
    if agents is _MISSING:
        errors.append("agents is required: the ordered role path that produced "
                      "this answer")
    elif not isinstance(agents, list) or not all(isinstance(a, str) for a in agents):
        errors.append("agents must be a list of role strings")
    elif "router" not in agents:
        errors.append("agents must include 'router': every question passes through "
                      "the orchestrator")
    elif set(agents) - set(ALL_ROLES):
        errors.append(f"unknown agent roles: {sorted(set(agents) - set(ALL_ROLES))}")

    return errors


def safe_abstention(
    question_id: str,
    reason: str,
    *,
    agents: tuple[str, ...] = ("router",),
    flags: tuple[str, ...] = (),
    answer: str = "",
) -> dict[str, Any]:
    """A response that is always contract-valid, for when nothing else is.

    Used by the exception barrier and by the outbound guard when a response
    cannot be repaired. A well-formed abstention scores nothing for the
    question but keeps availability and, more importantly, keeps the run going:
    a crashed request scores nothing for everything after it too.
    """
    cleaned = (reason or "").strip() or (
        "This question could not be answered from the records available.")
    return {
        "question_id": question_id,
        "answer": answer or cleaned,
        "answer_value": None,
        "abstained": True,
        "refused": False,
        "reason": cleaned,
        "citations": [],
        "confidence": 0.0,
        "flags": [f for f in flags if f in ALLOWED_FLAGS],
        "agents": list(agents) if "router" in agents else ["router", *agents],
    }
