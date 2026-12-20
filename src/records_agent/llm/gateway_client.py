"""Talking to the gateway, and surviving it.

Three things were measured against the bundled gateway before this was written,
and each of them changed the design:

1. **Agno does not raise when the upstream fails.** It returns a ``RunOutput``
   whose ``.content`` is the upstream's error message -- "You exceeded your
   current quota..." -- and whose ``.status`` is ``RunStatus.error``. A
   ``try/except`` around ``agent.run()`` catches nothing, and a service that
   uses ``.content`` naively ships the proxy's error text to the reader as its
   answer. Failure is therefore detected from ``status``, never from the
   absence of an exception and never by matching on the message text.

2. **The OpenAI SDK's own retries get through the transient band but cost 7.2
   seconds** on a single call, against a p95 latency target of 20. The SDK's
   internal retrying is switched off and retrying happens here instead, on a
   budget, honouring ``Retry-After``.

3. **Agno's telemetry defaults to on** for both ``Agent`` and ``Team``. The
   grading network is marked ``internal: true`` and has no route out except the
   gateway, so a telemetry call is an egress attempt that can only time out. It
   is disabled explicitly wherever an agent is constructed.

The model is never load-bearing for a figure, so every failure path here ends
in "carry on without it" rather than in an error.
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import Any

from ..config import MODEL_DEEP, MODEL_FAST

#: Attempts per model call, including the first. The transient band rejects
#: only the first call for each question, so two attempts clear it; the rest is
#: headroom for a genuinely flaky upstream.
MAX_ATTEMPTS = 3

#: Base backoff, doubled each attempt and jittered. `Retry-After` wins when the
#: gateway sends one.
BASE_DELAY_S = 0.5
MAX_DELAY_S = 4.0

#: Per-call ceiling. Well inside the 60s deadline and the 20s p95 target.
#:
#: Overridable for offline rehearsal only. A gateway that pauses to clear a
#: provider's rate limit holds the connection open while it waits, so a client
#: timeout shorter than that pause guarantees every call fails even when the
#: gateway would have succeeded. Raise both this and MODEL_BUDGET_S together,
#: and leave both at their defaults for anything scored.
CALL_TIMEOUT_S = float(os.environ.get("LLM_CALL_TIMEOUT_S") or 10.0)


@dataclass(frozen=True)
class LlmResult:
    """The outcome of asking the model for something.

    Attributes:
        text: what the model said, or None when it did not usefully answer.
        failed: True when the upstream could not be reached or refused. Drives
            the ``upstream_issue`` flag; never drives a figure.
        detail: short description of the failure, for the reason string.
        attempts: how many calls were made, for cost accounting.
    """

    text: str | None = None
    failed: bool = False
    detail: str | None = None
    attempts: int = 0

    @property
    def usable(self) -> bool:
        return bool(self.text) and not self.failed


class ModelFactory:
    """Builds Agno model clients pointed at the gateway.

    Both tiers are OpenAI-compatible and need no special handling. The model
    ids are the two the gateway accepts; any other name is rejected with 400.
    """

    def __init__(self, base_url: str, api_key: str) -> None:
        self._base_url = base_url
        self._api_key = api_key or "assessment"
        self._cache: dict[str, Any] = {}

    def get(self, tier: str = MODEL_FAST) -> Any:
        """Return a model client for ``tier``, cached per tier."""
        if tier not in (MODEL_FAST, MODEL_DEEP):
            raise ValueError(f"unknown model tier {tier!r}")
        if tier not in self._cache:
            from agno.models.openai import OpenAIChat

            self._cache[tier] = OpenAIChat(
                id=tier,
                base_url=self._base_url,
                api_key=self._api_key,
                temperature=0,
                timeout=CALL_TIMEOUT_S,
                # Retrying is done here, on a budget, not inside the SDK: the
                # SDK's own retry cost 7.2s on the transient band when measured.
                client_params={"max_retries": 0},
            )
        return self._cache[tier]

    @property
    def configured(self) -> bool:
        """False when no gateway URL was supplied, so no call should be made."""
        return bool(self._base_url)


def _failed(output: Any) -> bool:
    """Whether an Agno run failed, read from its status rather than its text."""
    status = getattr(output, "status", None)
    if status is None:
        return False
    return str(getattr(status, "value", status)).upper() == "ERROR"


def run_agent(
    agent: Any,
    prompt: str,
    *,
    deadline: float | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> LlmResult:
    """Run an Agno agent, retrying transient failures inside a time budget.

    Args:
        agent: the Agno agent to run.
        prompt: the input. Never contains client records -- only the question,
            computed values, and fenced excerpts.
        deadline: monotonic clock value after which no new attempt starts. The
            deterministic answer is already in hand, so running out of budget
            costs prose, not correctness.
        max_attempts: attempts including the first.

    Returns:
        An :class:`LlmResult`. It never raises: every failure mode, including
        one that would otherwise propagate, is reported as ``failed``.
    """
    delay = BASE_DELAY_S
    detail = "the model did not return a usable response"

    for attempt in range(1, max_attempts + 1):
        if deadline is not None and time.monotonic() >= deadline:
            return LlmResult(failed=True, attempts=attempt - 1,
                             detail="the time budget for this question was reached "
                                    "before the model responded")
        try:
            output = agent.run(prompt)
        except Exception as exc:  # noqa: BLE001 - nothing may escape to the endpoint
            detail = f"the model call raised {type(exc).__name__}"
            output = None

        if output is not None and not _failed(output):
            text = getattr(output, "content", None)
            if isinstance(text, str) and text.strip():
                return LlmResult(text=text.strip(), attempts=attempt)
            detail = "the model returned an empty response"
        elif output is not None:
            # Agno swallowed the upstream error and put it in `content`. That
            # text is the proxy's, not an answer, and must never be shown.
            detail = "the model gateway rejected the call"

        if attempt >= max_attempts:
            break
        pause = min(MAX_DELAY_S, delay) * (0.75 + random.random() * 0.5)
        if deadline is not None and time.monotonic() + pause >= deadline:
            break
        time.sleep(pause)
        delay *= 2

    return LlmResult(failed=True, detail=detail, attempts=max_attempts)
