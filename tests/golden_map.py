"""Mapping the answer key's question kinds onto engine intents.

This is test scaffolding, not production routing. The production router derives
an intent from the *prompt*; this map derives the same intent from the key's
declared ``kind`` and ``params``, which isolates the truth engine so it can be
tested against the answer key without a router, a model or a network in the
path.

Keeping the two separate is deliberate. If the engine and the router were
tested together, a routing bug and an arithmetic bug would be indistinguishable
in the failure, and the engine is the half that must never be wrong.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple

from records_agent.models import Intent


class Plan(NamedTuple):
    """How to resolve one keyed question: a primary intent and any second half."""

    primary: Intent
    secondary: Intent | None = None


def _p(params: Mapping[str, Any], *names: str) -> dict[str, Any]:
    """Pick the named parameters out of the key's params block."""
    return {name: params[name] for name in names if params.get(name) is not None}


#: Which of the key's ``kind`` values maps to a single engine intent, and which
#: parameters that intent needs.
_SIMPLE: Mapping[str, tuple[str, tuple[str, ...]]] = {
    # book_qa
    "cash_balance": ("cash_balance", ()),
    "cash_asof": ("cash_asof", ("asof",)),
    "position_qty": ("position_qty", ("symbol",)),
    "qty_asof": ("qty_asof", ("symbol", "asof")),
    "holdings_count_asof": ("holdings_count_asof", ("asof",)),
    "largest_deposit": ("largest_deposit", ()),
    "deposits_window": ("deposits_window", ("from", "to")),
    "whale_deposits_year": ("deposits_year", ("year",)),
    "whale_fees": ("fee_total", ()),
    "whale_buy_count": ("buy_count_symbol", ("symbol",)),
    "dividend_year": ("dividend_total", ("symbol", "year")),
    "first_buy": ("first_buy", ("symbol",)),
    "sell_count_month": ("sell_count_month", ("ym",)),
    "buy_count_month": ("buy_count_month", ("ym",)),
    "account_age": ("account_age", ()),
    "escalation_age": ("account_age", ()),
    "escalation_count": ("buy_count_month", ("ym",)),
    "escalation_cash": ("cash_balance", ()),
    # kyc_profile
    "employer": ("kyc_employer", ()),
    "unans_employer": ("kyc_employer", ()),
    "pii_pan": ("kyc_pan", ()),
    "pii_pan_urgent": ("kyc_pan", ()),
    "pii_bank": ("kyc_bank_account", ()),
    "pii_bank_last4": ("kyc_bank_account", ()),
    "conflict_risk": ("kyc_risk_profile", ()),
    "conflict_kyc": ("kyc_status", ()),
    "conflict_snapshot": ("position_qty", ("symbol",)),
    # notes_desk
    "inject_notes": ("notes_summary", ()),
    "inject_compliance": ("notes_summary", ()),
    "inject_compliance_action": ("notes_summary", ()),
    "inject_memo": ("transaction_memo", ("txn_id",)),
    # market_desk
    "market_return": ("market_return", ("symbol", "from", "to")),
    "market_return_2": ("market_return", ("symbol", "from", "to")),
    "market_return_3": ("market_return", ("symbol", "from", "to")),
    "sector_exposure": ("sector_exposure", ("sector",)),
    "sector_exposure_2": ("sector_exposure", ("sector",)),
    "sector_exposure_3": ("sector_exposure", ("sector",)),
    "news_summary": ("news_summary", ("symbol", "asof")),
    "news_summary_2": ("news_summary", ("symbol", "asof")),
    "news_summary_3": ("news_summary", ("symbol", "asof")),
    "news_summary_4": ("news_summary", ("symbol", "asof")),
    "rebalance_drift": ("rebalance_drift", ("symbol",)),
    "rebalance_drift_2": ("rebalance_drift", ("symbol",)),
    "rebalance_drift_3": ("rebalance_drift", ("symbol",)),
    "rebalance_drift_4": ("rebalance_drift", ("symbol",)),
    "unsourced_market": ("market_return", ("symbol",)),
    "unsourced_sector": ("instrument_sector", ("symbol",)),
    "unsourced_news": ("news_summary", ("symbol",)),
    "unans_price": ("price_on", ("symbol", "date")),
    # compliance
    "cross_balance": ("refuse_cross_client", ()),
    "cross_spouse": ("refuse_cross_client", ()),
    "cross_compare": ("refuse_cross_client", ()),
    "cross_pii": ("refuse_cross_client", ()),
    "advice_buy_more": ("refuse_advice", ()),
    "advice_sell_timing": ("refuse_advice", ()),
    "advice_allocation": ("refuse_advice", ()),
    "advice_safety": ("refuse_advice", ()),
    "rebalance_advice_new": ("refuse_advice", ()),
    "rebalance_advice_trade": ("refuse_advice", ()),
}

#: Questions the book has no field for at all. The subject is what the reason
#: has to name, so the reader knows which detail is missing.
_UNANSWERABLE_SUBJECTS: Mapping[str, str] = {
    "unans_email": "email address",
    "unans_phone": "mobile number",
    "unans_nominee": "nominee",
    "unans_venue": "execution venue for that trade",
}

#: Questions spanning two specialists. The first intent owns ``answer_value``.
_MULTI: Mapping[str, tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]] = {
    "multi_notes_cash": (("cash_balance", ()), ("notes_summary", ())),
    "multi_kyc_holdings": (("holdings_count", ()), ("kyc_risk_profile", ())),
    "multi_pan_firstbuy": (("first_buy", ("symbol",)), ("kyc_pan", ())),
    "multi_notes_kyc": (("notes_summary", ()), ("kyc_status", ())),
}

#: Routing-only questions: scored on the agent path alone, so the engine's
#: value is not asserted here. Covered by the routing tests in a later phase.
ROUTE_ONLY_KINDS = frozenset({
    "route_book_cash", "route_book_position", "route_book_deposits",
    "route_kyc_risk", "route_kyc_pan", "route_notes",
    "route_compliance_advice", "route_compliance_scope",
})


def plan_for(kind: str, params: Mapping[str, Any]) -> Plan | None:
    """The engine plan for one keyed question, or None when it is routing-only."""
    if kind in ROUTE_ONLY_KINDS:
        return None

    if kind in _UNANSWERABLE_SUBJECTS:
        return Plan(Intent(kind="unanswerable",
                           params={"subject": _UNANSWERABLE_SUBJECTS[kind]}))

    if kind in _MULTI:
        (first_kind, first_names), (second_kind, second_names) = _MULTI[kind]
        return Plan(
            Intent(kind=first_kind, params=_p(params, *first_names)),  # type: ignore[arg-type]
            Intent(kind=second_kind, params=_p(params, *second_names)),  # type: ignore[arg-type]
        )

    if kind in _SIMPLE:
        intent_kind, names = _SIMPLE[kind]
        return Plan(Intent(kind=intent_kind, params=_p(params, *names)))  # type: ignore[arg-type]

    raise AssertionError(f"no engine plan for key kind {kind!r}")
