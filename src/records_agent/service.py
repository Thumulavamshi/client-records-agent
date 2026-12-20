"""The answering pipeline, independent of the web framework.

One question in, one contract-valid response out. Kept apart from
:mod:`records_agent.app` so the whole path -- routing, resolution, prose, guardrails --
is testable without an HTTP server and without a model.

The order is fixed and each step can only narrow what the next one may do:

    route -> resolve -> verify -> prose -> assemble -> outbound barrier

Everything that decides the score happens before the model is consulted. By the
time prose is written the figure, the citations and the abstain/refuse decision
are already final, so a failed upstream costs wording and nothing else.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .agents.ecosystem import Ecosystem
from .agents import tools
from .answer.assemble import assemble
from .answer.prose import compose, template_prose
from .config import MODEL_BUDGET_S, MODEL_FAST
from .data.book import BookIndex
from .data.market import MarketIndex
from .guardrails import enforce, pii, safe_abstention
from .models import QuestionEnvelope
from .telemetry import QuestionRecord, TelemetryLog, _clean

#: Leave the deadline well before the runner's 60s cut-off. A late answer is
#: recorded as no answer at all, so the budget is spent early or not at all.
DEFAULT_DEADLINE_S = 45.0


@dataclass
class AnswerOutcome:
    """A response and what happened while producing it."""

    response: dict[str, Any]
    notes: tuple[str, ...] = ()
    upstream_failed: bool = False


class AnswerService:
    """Answers one question at a time, and never raises while doing it."""

    def __init__(
        self,
        book: BookIndex,
        market: MarketIndex,
        model_factory: Any | None = None,
        *,
        use_model: bool = True,
        telemetry: TelemetryLog | None = None,
    ) -> None:
        self._book = book
        self._market = market
        self._ecosystem = Ecosystem(book, market, model_factory)
        self._model_factory = model_factory
        self._use_model = use_model and model_factory is not None
        self._telemetry = telemetry

    @property
    def ecosystem(self) -> Ecosystem:
        return self._ecosystem

    def roster(self) -> dict[str, Any]:
        from .agents.roster import build_roster

        return build_roster()

    # -- the whole path ------------------------------------------------------

    def answer(self, envelope: QuestionEnvelope,
               deadline_s: float = DEFAULT_DEADLINE_S) -> AnswerOutcome:
        """Answer one question. Always returns a contract-valid response.

        The exception barrier is total on purpose: a question that raises would
        otherwise become a non-200, which the runner records as no response at
        all. A well-formed abstention scores nothing for that question; a
        crashed request risks everything after it.
        """
        started = time.monotonic()
        try:
            return self._answer(envelope, started, deadline_s)
        except Exception as exc:  # noqa: BLE001 - nothing may escape here
            return AnswerOutcome(
                response=safe_abstention(
                    envelope.question_id,
                    "This question could not be completed because the service hit "
                    "an internal error, so no figure is being reported for it.",
                ),
                notes=(f"internal error: {type(exc).__name__}: {exc}",),
            )

    def _answer(self, envelope: QuestionEnvelope, started: float,
                deadline_s: float) -> AnswerOutcome:
        plan = self._ecosystem.plan(envelope.client_id, envelope.prompt)

        # The model budget is the smaller of its own ceiling and what is left
        # of the question's deadline.
        budget_end = started + min(MODEL_BUDGET_S, deadline_s)

        if not plan.routing.rule_based and self._use_model:
            plan = self._reclassify(envelope, plan, budget_end)

        agent = None
        if self._use_model:
            role = self._ecosystem.specialist_for(plan.roles)
            try:
                agent = self._ecosystem.agents().get(role)
            except Exception:  # noqa: BLE001 - a missing model is not fatal
                agent = None

        # Tools read the scoped account from a context variable, so it has to
        # be bound for the duration of any agent run.
        token = tools.set_scope(self._ecosystem.engine, envelope.client_id)
        model_started = time.monotonic()
        try:
            prose, upstream_failed, note = compose(
                plan.parts,
                plan.resolution,
                prompt=envelope.prompt,
                agent=agent,
                deadline=budget_end,
            )
        finally:
            tools.reset_scope(token)
        model_ms = (time.monotonic() - model_started) * 1000.0
        draft = template_prose(plan.parts, plan.resolution)

        assembled = assemble(
            envelope.question_id,
            plan.resolution,
            answer=prose,
            roles=plan.roles,
            upstream_failed=upstream_failed,
        )

        response, report = enforce(
            assembled,
            question_id=envelope.question_id,
            client_id=envelope.client_id,
            prompt=envelope.prompt,
            book=self._book,
            market=self._market,
        )

        notes = plan.notes + tuple(report.repairs) + tuple(report.violations)
        if note:
            notes += (note,)

        self._log(envelope, plan, response, report, started=started,
                  model_ms=model_ms, draft=draft, model_note=note,
                  upstream_failed=upstream_failed, model_used=agent is not None)

        return AnswerOutcome(response=response, notes=notes,
                             upstream_failed=upstream_failed)

    def _log(self, envelope: QuestionEnvelope, plan: Any, response: dict[str, Any],
             report: Any, *, started: float, model_ms: float, draft: str,
             model_note: str | None, upstream_failed: bool,
             model_used: bool) -> None:
        """Record one question. Never lets a diagnostic failure cost an answer."""
        if self._telemetry is None:
            return
        try:
            citations = list(response.get("citations") or [])
            foreign = [c for c in citations
                       if (owner := self._book.owner_of(c)) is not None
                       and owner != envelope.client_id]
            shipped_text = "\n".join(
                str(response.get(k) or "") for k in ("answer", "reason", "answer_value"))

            self._telemetry.record(QuestionRecord(
                question_id=envelope.question_id,
                client_id=envelope.client_id,
                prompt=envelope.prompt,
                agents=list(response.get("agents") or []),
                intents=[i.kind for i in plan.routing.intents],
                intent_params={i.kind: dict(i.params) for i in plan.routing.intents},
                rule_based=plan.routing.rule_based,
                model_tier=MODEL_FAST if model_used else None,
                model_used=model_used,
                model_outcome=model_note,
                total_ms=round((time.monotonic() - started) * 1000.0, 1),
                model_ms=round(model_ms, 1),
                answer_value=response.get("answer_value"),
                citations=citations,
                citation_count=len(citations),
                flags=list(response.get("flags") or []),
                abstained=bool(response.get("abstained")),
                refused=bool(response.get("refused")),
                reason=_clean(response.get("reason")),
                confidence=float(response.get("confidence") or 0.0),
                draft_prose=_clean(draft),
                final_prose=_clean(response.get("answer")),
                prose_changed_by_model=(model_note == "model rewrite accepted"),
                barrier_repairs=list(report.repairs),
                barrier_violations=list(report.violations),
                downgraded=bool(report.downgraded),
                # Audited on what actually shipped, not on what we intended.
                pii_clean=not pii.contains_raw_identifier(shipped_text),
                scope_clean=not foreign,
                foreign_citations=foreign,
                verifier_passed=bool(plan.verified),
            ))
        except Exception:  # noqa: BLE001 - diagnostics never break a run
            pass

    def _reclassify(self, envelope: QuestionEnvelope, plan: Any,
                    budget_end: float) -> Any:
        """Ask the model what an unclassifiable question is asking for.

        Only ever reached when the rule table found nothing, which on the
        practice set is never. If the model is unavailable or its label is not
        recognised, the original abstention stands -- a guessed classification
        would answer the wrong question confidently.
        """
        from .agents.classifier import classify

        try:
            router_agent = self._ecosystem.agents().get("router")
            if router_agent is None:
                return plan
            kind = classify(router_agent, envelope.prompt, deadline=budget_end)
        except Exception:  # noqa: BLE001 - the abstention is already valid
            return plan
        if kind is None:
            return plan
        return self._ecosystem.plan_for_kind(
            envelope.client_id, envelope.prompt, kind)
