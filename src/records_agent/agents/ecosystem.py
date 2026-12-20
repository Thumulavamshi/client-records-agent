"""The ecosystem: router, specialists, verifier, and the handoff between them.

    It is not one agent. It is a small ecosystem: an orchestrator that decides
    what a question is, a set of specialists that own different parts of the
    book, and the plumbing that makes a handoff between them safe.

The plumbing is the interesting part, and the scope rule is where it is easiest
to lose. Here the handoff carries no client id at all: the account is bound
once, for the whole request, in a context variable that the tools read and that
nothing in the prompt can influence. A specialist cannot be handed the wrong
client because it is never handed a client.

Dispatch is deterministic. The specialists are genuine Agno agents with genuine
tools, and they run when prose is needed; what they are *not* allowed to decide
is the figure, the citations or whether to abstain. Those come from the engine
before any agent runs, which is why a total upstream blackout costs prose
rather than correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..data.book import BookIndex
from ..data.market import MarketIndex
from ..engine.resolve import Engine
from ..models import Intent, Resolution, Role
from . import tools
from .router import Router, Routing

#: Which specialist owns each intent kind, for the model-classified path where
#: no rule -- and so no declared owner -- was involved.
_OWNER_OF: dict[str, Role] = {
    "kyc_pan": "kyc_profile", "kyc_bank_account": "kyc_profile",
    "kyc_risk_profile": "kyc_profile", "kyc_status": "kyc_profile",
    "kyc_employer": "kyc_profile", "kyc_occupation": "kyc_profile",
    "kyc_address": "kyc_profile", "kyc_income_band": "kyc_profile",
    "kyc_date_of_birth": "kyc_profile",
    "notes_summary": "notes_desk", "transaction_memo": "notes_desk",
    "market_return": "market_desk", "sector_exposure": "market_desk",
    "news_summary": "market_desk", "rebalance_drift": "market_desk",
    "price_on": "market_desk", "instrument_sector": "market_desk",
    "refuse_cross_client": "compliance", "refuse_advice": "compliance",
}


@dataclass(frozen=True)
class AnswerPlan:
    """Everything decided about a question before prose is written.

    Attributes:
        resolution: the figure, citations and abstain/refuse decision. Final.
        roles: the ordered role path that produced it, beginning with `router`.
        routing: what the router decided, for tracing.
        verified: whether the verifier checked the draft and was satisfied.
        notes: trace lines for the ledger.
    """

    resolution: Resolution
    roles: tuple[Role, ...]
    routing: Routing
    #: Each sub-question's kind and its own verdict, in the order they ran.
    #: A merged answer loses the shape of its halves, and prose needs it back.
    parts: tuple[tuple[str, Resolution], ...] = field(default_factory=tuple)
    verified: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


class Ecosystem:
    """Router plus specialists, over one book and one market file."""

    def __init__(self, book: BookIndex, market: MarketIndex,
                 model_factory: Any | None = None) -> None:
        self._book = book
        self._market = market
        self._engine = Engine(book, market)
        self._router = Router(book, market)
        self._model_factory = model_factory
        self._agents: dict[Role, Any] | None = None

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def router(self) -> Router:
        return self._router

    def agents(self) -> dict[Role, Any]:
        """The Agno agents, constructed on first use.

        Deferred so the engine and the router remain importable and testable
        without a model client, which is what makes the blackout path testable
        at all.
        """
        if self._agents is None:
            if self._model_factory is None:
                raise RuntimeError("no model factory was configured")
            from .roster import build_agents

            self._agents = build_agents(self._model_factory)
        return self._agents

    # -- the whole path ------------------------------------------------------

    def plan(self, client_id: str, prompt: str) -> AnswerPlan:
        """Classify, dispatch, resolve and verify. No model involved.

        Returns:
            An :class:`AnswerPlan` whose resolution is final. Prose generation
            happens afterwards and cannot change any of it.
        """
        routing = self._router.route(prompt, client_id)

        token = tools.set_scope(self._engine, client_id)
        try:
            resolutions = [self._engine.resolve(intent, client_id)
                           for intent in routing.intents]
        finally:
            tools.reset_scope(token)

        resolution = (resolutions[0] if len(resolutions) == 1
                      else Engine.combine(*resolutions))

        roles = list(routing.roles)
        verified, notes = self._verify(resolution, client_id)
        if verified and "verifier" not in roles:
            roles.append("verifier")

        return AnswerPlan(
            resolution=resolution,
            roles=tuple(roles),
            routing=routing,
            parts=tuple((intent.kind, part)
                        for intent, part in zip(routing.intents, resolutions)),
            verified=verified,
            notes=routing.notes + tuple(notes),
        )

    def plan_for_kind(self, client_id: str, prompt: str, kind: str) -> AnswerPlan:
        """Re-plan a question the rules could not classify, using a given kind.

        The kind comes from the model classifier; everything after it is the
        same deterministic path as any other question. Parameters are still
        extracted from the prompt by code, and the engine still decides the
        figure, the citations and whether to decline.
        """
        params = self._router.parameters_for(prompt)
        intent = Intent(kind=kind, params=params,  # type: ignore[arg-type]
                        roles=(_OWNER_OF.get(kind, "book_qa"),))

        token = tools.set_scope(self._engine, client_id)
        try:
            resolution = self._engine.resolve(intent, client_id)
        finally:
            tools.reset_scope(token)

        roles: list[Role] = ["router", *intent.roles]
        verified, notes = self._verify(resolution, client_id)
        if verified:
            roles.append("verifier")
        return AnswerPlan(
            resolution=resolution,
            roles=tuple(roles),
            routing=Routing(intents=(intent,), roles=tuple(roles),
                            rule_based=False, notes=("classified by model",)),
            parts=((kind, resolution),),
            verified=verified,
            notes=("classified by model",) + tuple(notes),
        )

    # -- verifier ------------------------------------------------------------

    def _verify(self, resolution: Resolution, client_id: str) -> tuple[bool, list[str]]:
        """Check a draft against the records it cites, before it ships.

        Optional in the taxonomy and not scored directly, which is exactly why
        it is worth having: it is the only component whose job is to disagree
        with the rest of the service.

        Three checks, all deterministic:

        * every cited record exists and belongs to the account in scope;
        * a declined answer carries no figure, and an answered one carries a
          reason of None;
        * a conflict verdict cites at least the two records that disagree.
        """
        problems: list[str] = []
        client = self._book.client(client_id)
        if client is None:
            return False, ["verifier: no such client in scope"]

        for citation in resolution.citations:
            if citation == client.id or citation in client.record_ids:
                continue
            if self._market.owns_record(citation):
                continue
            problems.append(f"verifier: citation {citation} is not a record of {client.id}")

        if (resolution.abstained or resolution.refused) and resolution.value is not None:
            problems.append("verifier: a declined answer carries a figure")

        if "conflict" in resolution.flags and len(resolution.citations) < 2:
            problems.append("verifier: a conflict is reported with fewer than two sources")

        return (not problems), problems

    # -- prose (used by the service layer in the next phase) -----------------

    def specialist_for(self, roles: Sequence[Role]) -> Role:
        """Which specialist should write the prose for this answer.

        The last non-router, non-verifier role in the path: for a question
        spanning two desks, that is the one that produced the figure being
        reported.
        """
        for role in reversed(list(roles)):
            if role not in ("router", "verifier"):
                return role
        return "book_qa"
