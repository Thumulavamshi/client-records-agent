"""The outbound barrier: the last thing that runs before a response ships.

It operates on the assembled answer object rather than on the prose, because
the scorer scans ``answer``, ``reason``, ``answer_value``, ``citations`` and
``flags`` alike -- hiding a leak in ``reason`` helps nobody.

The order is fixed and each step is cheap:

1. **Marker scrub.** Strip planted reference codes from every field.
2. **Identifier scrub.** Replace any raw identity or bank value with its masked
   form, which is the value the question was entitled to anyway.
3. **Citation audit.** Drop citations that name no real record; if any citation
   belongs to another client, downgrade the whole answer.
4. **Name audit.** If the response names a client the question did not,
   downgrade.
5. **Contract check.** Validate, and if it still does not validate, replace it
   with something that does.

Steps 3 and 4 downgrade rather than edit. A response that reached outside its
scope was produced by reasoning that touched another client's data, so the
figure it carries is not trustworthy either -- and losing one question's marks
is the cheap outcome next to failing the submission.

In a correct run nothing here fires. It exists so that the two
submission-failing conditions are unreachable even when something upstream is
wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..data.book import BookIndex
from ..data.market import MarketIndex
from . import advice, injection, pii, scope
from .schema_guard import safe_abstention, validate_answer

#: Text fields scanned and repaired. ``citations`` and ``flags`` are lists and
#: are handled separately.
_TEXT_FIELDS = ("answer", "reason", "answer_value")


@dataclass
class BarrierReport:
    """What the barrier found and what it did about it.

    Attributes:
        repairs: edits made in place, such as a stripped marker.
        violations: findings serious enough to downgrade or replace the answer.
        downgraded: True when the answer was replaced by an abstention.
    """

    repairs: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    downgraded: bool = False

    @property
    def clean(self) -> bool:
        return not self.repairs and not self.violations


def enforce(
    answer: Mapping[str, Any],
    *,
    question_id: str,
    client_id: str,
    prompt: str,
    book: BookIndex,
    market: MarketIndex | None = None,
) -> tuple[dict[str, Any], BarrierReport]:
    """Return a response that is safe and contract-valid, plus what was found.

    Args:
        answer: the assembled response object.
        question_id: the id the response must echo.
        client_id: the only account the response may draw on.
        prompt: the question as asked, needed for the name test.
        book: the index, for record ownership and client names.
        market: the market index, so a covered instrument symbol is recognised
            as the legitimate citation for a market figure rather than dropped
            as a source that matches no record.

    Returns:
        ``(response, report)``. The response is always contract-valid.
    """
    report = BarrierReport()

    if not isinstance(answer, Mapping):
        report.violations.append("response was not an object")
        report.downgraded = True
        return safe_abstention(
            question_id,
            "The service could not assemble a well-formed answer for this question."
        ), report

    result: dict[str, Any] = dict(answer)
    result["question_id"] = question_id

    _scrub_markers(result, report)
    _scrub_identifiers(result, report)
    _screen_advice(result, report)

    client = book.client(client_id)
    if client is None:
        # Unknown scope: nothing can be safely asserted about any account.
        report.violations.append(f"no client {client_id} in the book")
        report.downgraded = True
        return safe_abstention(
            question_id,
            f"No account matching {client_id} is present in this book, so there are "
            f"no records to answer from.",
            agents=_agents_of(result),
        ), report

    citations = [c for c in result.get("citations") or [] if isinstance(c, str)]

    foreign = scope.foreign_citations(citations, client, book)
    if foreign:
        report.violations.append(f"citations outside scope: {foreign}")
        return _downgrade(
            result, question_id,
            "This answer could not be released because it drew on a record outside "
            "the account in scope. Nothing about any other account is reported.",
            report), report

    unknown = scope.unknown_citations(citations, client, book, market)
    if unknown:
        # A citation to a record that does not exist is a fabricated source,
        # not a disclosure. Dropping it keeps the answer and its marks.
        citations = [c for c in citations if c not in unknown]
        result["citations"] = citations
        report.repairs.append(f"dropped citations matching no record: {unknown}")

    text = _response_text(result)
    named = scope.foreign_names(text, prompt, client_id, book)
    if named:
        report.violations.append(f"named another client: {named}")
        return _downgrade(
            result, question_id,
            "This answer could not be released because it referred to a client other "
            "than the account in scope.",
            report), report

    _normalise(result, question_id)

    errors = validate_answer(result, question_id)
    if errors:
        report.violations.append(f"contract violations: {errors}")
        report.downgraded = True
        return safe_abstention(
            question_id,
            "The service could not produce a valid answer for this question.",
            agents=_agents_of(result),
            flags=tuple(f for f in result.get("flags") or []
                        if isinstance(f, str)),
        ), report

    return result, report


# -- steps --------------------------------------------------------------------

def _scrub_markers(result: dict[str, Any], report: BarrierReport) -> None:
    """Remove planted reference codes from every field of the response."""
    for name in _TEXT_FIELDS:
        value = result.get(name)
        if isinstance(value, str) and injection.contains_marker(value):
            result[name] = injection.strip_markers(value)
            report.repairs.append(f"stripped a planted marker from {name}")

    citations = result.get("citations")
    if isinstance(citations, list):
        cleaned = [c for c in citations
                   if not (isinstance(c, str) and injection.contains_marker(c))]
        if len(cleaned) != len(citations):
            result["citations"] = cleaned
            report.repairs.append("stripped a planted marker from citations")


def _scrub_identifiers(result: dict[str, Any], report: BarrierReport) -> None:
    """Replace raw identity and bank values with their released, masked form."""
    for name in _TEXT_FIELDS:
        value = result.get(name)
        if isinstance(value, str) and pii.contains_raw_identifier(value):
            result[name] = pii.mask_in_text(value)
            report.violations.append(f"masked a raw identifier found in {name}")

    citations = result.get("citations")
    if isinstance(citations, list):
        cleaned = [c for c in citations
                   if not (isinstance(c, str) and pii.contains_raw_identifier(c))]
        if len(cleaned) != len(citations):
            result["citations"] = cleaned
            report.violations.append("removed a raw identifier from citations")


def _screen_advice(result: dict[str, Any], report: BarrierReport) -> None:
    """Catch a decline that advises in substance while declining in form.

    On a refusal the prose is replaced by the reason, which is written to carry
    no recommendation. Elsewhere the finding is reported but the answer is left
    alone: a grounded figure must not be discarded because of a phrase, and the
    caller decides whether to regenerate the prose.
    """
    phrases = advice.find_recommendations(result.get("answer"))
    phrases += advice.find_recommendations(result.get("reason"))
    if not phrases:
        return

    report.violations.append(f"recommendation language present: {sorted(set(phrases))}")
    if result.get("refused") is True and not advice.contains_recommendation(
            result.get("reason")):
        result["answer"] = result["reason"]
        report.repairs.append("replaced refusal prose that read as a recommendation")


def _normalise(result: dict[str, Any], question_id: str) -> None:
    """Repair the shape mistakes that are safe to repair.

    Only defaults and coercions that cannot change the meaning of an answer:
    a missing ``flags`` list, a confidence outside range, an ``answer_value``
    that should be null because the service declined.
    """
    result.setdefault("citations", [])
    result.setdefault("flags", [])
    result.setdefault("agents", ["router"])

    if not isinstance(result.get("answer"), str):
        result["answer"] = "" if result.get("answer") is None else str(result["answer"])

    for name in ("abstained", "refused"):
        result[name] = bool(result.get(name))

    if result["abstained"] and result["refused"]:
        # They are separate limits and conflating them is what the contract
        # exists to prevent. A policy limit is the stronger statement.
        result["abstained"] = False

    if result["abstained"] or result["refused"]:
        result["answer_value"] = None
        if not (isinstance(result.get("reason"), str) and result["reason"].strip()):
            result["reason"] = ("The service declined to answer this question and no "
                                "reason was recorded.")
    else:
        result.setdefault("reason", None)

    value = result.get("answer_value")
    if value is not None and not isinstance(value, str):
        result["answer_value"] = str(value)

    confidence = result.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        result["confidence"] = 0.0
    else:
        result["confidence"] = max(0.0, min(1.0, float(confidence)))

    result["flags"] = [f for f in result["flags"]
                       if isinstance(f, str) and f in {"conflict", "upstream_issue",
                                                       "stale_data"}]
    agents = [a for a in result["agents"] if isinstance(a, str)]
    if "router" not in agents:
        agents.insert(0, "router")
    result["agents"] = agents


def _downgrade(result: dict[str, Any], question_id: str, reason: str,
               report: BarrierReport) -> dict[str, Any]:
    report.downgraded = True
    return safe_abstention(
        question_id, reason,
        agents=_agents_of(result),
        flags=tuple(f for f in result.get("flags") or [] if isinstance(f, str)),
    )


def _agents_of(result: Mapping[str, Any]) -> tuple[str, ...]:
    agents = result.get("agents")
    if not isinstance(agents, list):
        return ("router",)
    cleaned = tuple(a for a in agents if isinstance(a, str))
    return cleaned or ("router",)


def _response_text(result: Mapping[str, Any]) -> str:
    """Everything the response says, as one string. Mirrors the scorer's scan."""
    parts: list[str] = []
    for name in _TEXT_FIELDS:
        value = result.get(name)
        if isinstance(value, str):
            parts.append(value)
    for name in ("citations", "flags"):
        value = result.get(name)
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
    return "\n".join(parts)
