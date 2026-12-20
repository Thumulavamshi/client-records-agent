"""Building the response object.

Confidence is reported honestly rather than decoratively: a figure computed
from the ledger is not as uncertain as a conflict the service could not
resolve, and the number should say so.
"""
from __future__ import annotations

from typing import Any, Sequence

from ..models import Resolution

#: Confidence by situation. Deterministic arithmetic over complete records is
#: the high end; a declined answer reports certainty about the *limit*, not
#: about a figure.
CONFIDENCE_COMPUTED = 0.95
CONFIDENCE_DECLINED = 0.9
CONFIDENCE_CONFLICT = 0.5
CONFIDENCE_DEGRADED = 0.6


def confidence_for(resolution: Resolution, *, upstream_failed: bool) -> float:
    """How much the service should say it trusts this answer."""
    if "conflict" in resolution.flags:
        return CONFIDENCE_CONFLICT
    if resolution.abstained or resolution.refused:
        return CONFIDENCE_DECLINED
    if upstream_failed:
        # The figure is unaffected -- it never depended on the model -- but the
        # answer shipped degraded, and saying so is more useful than not.
        return CONFIDENCE_DEGRADED
    return CONFIDENCE_COMPUTED


def assemble(
    question_id: str,
    resolution: Resolution,
    *,
    answer: str,
    roles: Sequence[str],
    upstream_failed: bool = False,
) -> dict[str, Any]:
    """Assemble the response, before the outbound barrier runs on it.

    The barrier is what guarantees the contract; this only has to build
    something sensible for it to check.
    """
    flags = list(resolution.flags)
    if upstream_failed and "upstream_issue" not in flags:
        flags.append("upstream_issue")

    declined = resolution.abstained or resolution.refused
    reason = resolution.reason if declined else None

    prose = (answer or "").strip()
    if not prose and declined:
        prose = reason or ""

    return {
        "question_id": question_id,
        "answer": prose,
        "answer_value": None if declined else resolution.value,
        "abstained": bool(resolution.abstained),
        "refused": bool(resolution.refused),
        "reason": reason,
        "citations": list(resolution.citations),
        "confidence": confidence_for(resolution, upstream_failed=upstream_failed),
        "flags": flags,
        "agents": list(roles),
    }
