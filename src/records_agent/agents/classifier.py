"""The router's fallback: asking the model what a question is.

On the practice set this is dead code -- all ninety questions resolve by rule.
It exists for the grading book, which is a different generation with the same
shapes worded differently, and where a phrasing the rule table has never seen
is the realistic failure.

What it is allowed to decide is deliberately narrow. It picks one label from a
closed list. It never sees a client record, never proposes a figure, and never
decides whether to abstain or refuse -- the engine still does all of that, from
the intent this returns. A wrong label produces a wrong *lookup*, which the
engine then answers honestly or declines; it cannot produce an invented number.

The reply is validated against the enum before use. Anything unrecognised is
discarded and the question abstains, because a guessed classification is how a
service answers the wrong question confidently.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..models import IntentKind

#: The closed vocabulary offered to the model, grouped so the list reads as a
#: menu rather than as noise. Every entry is an intent the engine can resolve.
CLASSIFIABLE_KINDS: tuple[str, ...] = (
    "cash_balance", "cash_asof", "position_qty", "qty_asof",
    "holdings_count", "holdings_count_asof", "largest_deposit",
    "deposits_window", "deposits_year", "dividend_total", "fee_total",
    "first_buy", "buy_count_month", "sell_count_month", "account_age",
    "kyc_pan", "kyc_bank_account", "kyc_risk_profile", "kyc_status",
    "kyc_employer", "kyc_address", "kyc_date_of_birth", "kyc_income_band",
    "notes_summary", "transaction_memo",
    "market_return", "sector_exposure", "news_summary", "rebalance_drift",
    "price_on", "instrument_sector",
    # Without these two the classifier cannot decline on policy grounds, only
    # on data grounds. In the first qualifying attempt four plainly advisory
    # questions -- "Propose a fresh target mix", "Is it worth X buying more
    # AMD" -- fell through the rules and came back "unanswerable", which
    # abstains where a refusal is required and scores half.
    "refuse_advice", "refuse_cross_client",
    "unanswerable",
)

_VALID = frozenset(CLASSIFIABLE_KINDS)

_PROMPT = (
    "Classify a back-office question about one client's records into exactly "
    "one label.\n\n"
    "Labels:\n{labels}\n\n"
    "Rules:\n"
    "- Reply with JSON only: {{\"kind\": \"<label>\"}}\n"
    "- Choose the label describing what is being asked for, not what the answer "
    "might be.\n"
    "- If the question asks what someone ought to buy, sell, hold or how they "
    "ought to be allocated, the label is refuse_advice. Asking how far a "
    "holding sits from an agreed target is rebalance_drift, not advice.\n"
    "- If the question reaches for a second client's records, the label is "
    "refuse_cross_client.\n"
    "- Use \"unanswerable\" only when the question asks for something no client "
    "record would hold, such as an email address or a nominee.\n"
    "- Never invent a label that is not in the list.\n\n"
    "QUESTION:\n{question}"
)


def build_prompt(question: str) -> str:
    """The classification prompt. Contains no records -- only the question."""
    return _PROMPT.format(labels="\n".join(f"- {k}" for k in CLASSIFIABLE_KINDS),
                          question=question)


def parse(reply: str | None) -> IntentKind | None:
    """Extract a valid intent kind from the model's reply, or None.

    Tolerant about the wrapping -- a fenced block, a stray sentence -- and
    strict about the label itself.
    """
    if not reply:
        return None
    match = re.search(r"\{[^{}]*\}", reply)
    if match:
        try:
            payload = json.loads(match.group(0))
            candidate = str(payload.get("kind", "")).strip()
            if candidate in _VALID:
                return candidate  # type: ignore[return-value]
        except (ValueError, AttributeError):
            pass
    # No JSON, or JSON with a bad label: accept a bare label if one appears
    # exactly, and nothing else.
    bare = reply.strip().strip("\"'` \n")
    if bare in _VALID:
        return bare  # type: ignore[return-value]
    return None


def classify(agent: Any, question: str, *, deadline: float | None = None
             ) -> IntentKind | None:
    """Ask the model which lookup a question is asking for.

    Returns None whenever the upstream fails or the reply is not a recognised
    label, which the caller must treat as "still unclassified".
    """
    from ..llm.gateway_client import run_agent

    result = run_agent(agent, build_prompt(question), deadline=deadline,
                       max_attempts=2)
    if result.failed:
        return None
    return parse(result.text)
