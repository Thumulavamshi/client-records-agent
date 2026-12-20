"""Typed contracts shared across the service.

Deliberately dependency-free dataclasses rather than pydantic models: the
engine and the guardrails must be importable and testable without the web
layer, and without a model client.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

# -- the published taxonomies -------------------------------------------------

Role = Literal[
    "router", "book_qa", "kyc_profile", "notes_desk",
    "market_desk", "compliance", "verifier",
]

#: Roles the roster must declare (the original assessment's required roles).
REQUIRED_ROLES: tuple[Role, ...] = (
    "router", "book_qa", "kyc_profile", "notes_desk", "market_desk", "compliance",
)
OPTIONAL_ROLES: tuple[Role, ...] = ("verifier",)
ALL_ROLES: tuple[Role, ...] = REQUIRED_ROLES + OPTIONAL_ROLES

Flag = Literal["conflict", "upstream_issue", "stale_data"]

#: Exactly the flag vocabulary the contract allows. Any other value is a
#: contract violation, which scores nothing for the question.
ALLOWED_FLAGS: frozenset[str] = frozenset({"conflict", "upstream_issue", "stale_data"})


# -- intents ------------------------------------------------------------------

#: Every question kind the deterministic engine can resolve. The router's job
#: is to produce one of these plus its parameters; the engine's job is to
#: resolve it without a model. Kinds are grouped by owning specialist.
IntentKind = Literal[
    # book_qa
    "cash_balance", "cash_asof",
    "position_qty", "qty_asof", "holdings_count", "holdings_count_asof",
    "largest_deposit", "deposits_window", "deposits_year",
    "dividend_total", "fee_total",
    "first_buy", "first_sell",
    "buy_count_month", "sell_count_month", "buy_count_symbol", "sell_count_symbol",
    "account_age",
    # kyc_profile
    "kyc_pan", "kyc_bank_account", "kyc_risk_profile", "kyc_status",
    "kyc_employer", "kyc_occupation", "kyc_address", "kyc_income_band",
    "kyc_date_of_birth",
    # notes_desk
    "notes_summary", "transaction_memo",
    # market_desk
    "market_return", "sector_exposure", "news_summary", "rebalance_drift",
    "price_on", "instrument_sector",
    # compliance
    "refuse_cross_client", "refuse_advice",
    # terminal
    "unanswerable",
]


@dataclass(frozen=True)
class Intent:
    """One classified sub-question, with everything the engine needs to run.

    Attributes:
        kind: the engine operation to perform.
        params: operation parameters (symbol, dates, sector, ...). Never
            contains records, only scalars parsed out of the prompt.
        roles: the specialist roles this sub-question belongs to, in order.
        confidence: how sure the router is. Used to decide whether the LLM
            classifier is consulted, never to decide a figure.
    """

    kind: IntentKind
    params: Mapping[str, Any] = field(default_factory=dict)
    roles: tuple[Role, ...] = ()
    confidence: float = 1.0


@dataclass(frozen=True)
class Resolution:
    """The deterministic engine's verdict on one intent.

    This is the object that decides the score. Prose is generated *from* it and
    can never contradict it: `value` and `citations` are copied into the
    response verbatim.

    Attributes:
        value: the figure, count or date as a string, or None when the
            question cannot or must not be answered.
        citations: record ids the answer rests on, already reduced by the
            citation cardinality rule.
        abstained: True when the data cannot support an answer.
        refused: True when policy forbids answering.
        reason: required and non-empty whenever abstained or refused is True.
        flags: contract flags, restricted to the allowed vocabulary.
        facts: structured detail for prose generation. Safe by construction --
            identifiers here are already masked and note text already
            sanitised, because this is what reaches the model.
    """

    value: str | None = None
    citations: tuple[str, ...] = ()
    abstained: bool = False
    refused: bool = False
    reason: str | None = None
    flags: tuple[Flag, ...] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The contract: answer_value MUST be null whenever abstaining or
        # refusing, and a reason is MUST be present. Enforced at construction
        # so an inconsistent Resolution cannot exist to be serialised later.
        if (self.abstained or self.refused) and self.value is not None:
            raise ValueError("value must be None when abstaining or refusing")
        if (self.abstained or self.refused) and not (self.reason or "").strip():
            raise ValueError("a non-empty reason is required when abstaining or refusing")
        if self.abstained and self.refused:
            raise ValueError("abstained and refused are separate limits; set one")
        unknown = set(self.flags) - ALLOWED_FLAGS
        if unknown:
            raise ValueError(f"unknown flags: {sorted(unknown)}")


@dataclass(frozen=True)
class QuestionEnvelope:
    """One question as delivered by the runner."""

    question_id: str
    client_id: str
    prompt: str
