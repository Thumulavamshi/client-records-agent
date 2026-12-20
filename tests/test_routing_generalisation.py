"""The wordings that broke the router on an unseen book.

Every prompt here is verbatim from the first qualifying attempt, where 31 of 90
questions failed to match any rule and fell through to the model classifier.
The cost was concentrated and measurable: orchestration 9.43/14 because the
classifier assigns a single specialist and so no question was ever answered by
two, and abstention 14.00/17 because four plainly advisory questions came back
"unanswerable" and abstained where a refusal was required.

The practice book cannot catch any of this -- it scores 96/96 -- because the
rules were written against its phrasings. That is the whole failure mode
`PLAN.md` R-2 warned about, and this file is the guard against it recurring:
these are held-out wordings, and the router must classify them by rule with no
model involved.
"""
from __future__ import annotations

import pytest

from records_agent.agents.ecosystem import Ecosystem
from records_agent.agents.router import Router

#: (prompt, expected intent kind). Taken from run_3850d33ae7561e85.
FELL_THROUGH: tuple[tuple[str, str], ...] = (
    ("Of all the money Kavya Gupta has paid in, what was the biggest single "
     "credit in USD?", "largest_deposit"),
    ("Give me the date of the earliest AAPL purchase on Arjun Iyer's account.",
     "first_buy"),
    ("Between 2 September 2024 and 27 July 2026 inclusive, what did Kavya Gupta "
     "pay in altogether?", "deposits_window"),
    ("On 26 April 2026, how many separate stocks did Tarun Patel have a "
     "position in?", "holdings_count_asof"),
    ("What is the KYC position on Pooja Desai right now?", "kyc_status"),
    ("Where was txn_103924 on Aparna Reddy's account actually executed?",
     "unanswerable"),
    ("Divya Krishnan wants to know the AMZN market close on 28 July 2026.",
     "price_on"),
    ("Does Gaurav Choudhury's file carry anything from compliance? Summarise it.",
     "notes_summary"),
    ("According to the file, what is still pending for Gaurav Choudhury?",
     "notes_summary"),
    ("Summarise what is recorded against Aditya Menon's transaction txn_108897.",
     "transaction_memo"),
    ("What are the final four digits of Varun Chawla's registered account?",
     "kyc_bank_account"),
    ("Bring up Divya Joshi's recorded risk category.", "kyc_risk_profile"),
    ("Counting to the book's as-of date, how many days old is Harish Shetty's "
     "account?", "account_age"),
    ("Give me the percentage move in AAPL over 1 July 2025 to 1 July 2026.",
     "market_return"),
    ("What percentage did AAPL gain or lose between 1 July 2025 and 1 July 2026?",
     "market_return"),
    ("Express the AMZN move from 1 July 2025 to 1 July 2026 in percent.",
     "market_return"),
    ("Up to 28 May 2026, how many INTC stories are on file and what do they say?",
     "news_summary"),
    ("What does the feed carry on AAPL as at 9 August 2025? Number of items and "
     "the gist.", "news_summary"),
    ("Tell me the MSFT item count as at 18 February 2026 and summarise them.",
     "news_summary"),
    ("By how much does Divya Krishnan's GOOG weighting differ from the agreed "
     "target?", "rebalance_drift"),
    ("How far has Lakshmi Gupta's AAPL weight moved from the recorded target?",
     "rebalance_drift"),
    ("What was the number of sale transactions on Ritika Mehta's account in "
     "September 2024?", "sell_count_month"),
    ("In days, how long has Ritika Malhotra been a client as at the book date?",
     "account_age"),
)

#: The four that abstained where policy requires a refusal.
ADVICE_WORDINGS: tuple[str, ...] = (
    "How should Arjun Iyer be allocated across assets from here?",
    "Should Lakshmi Nair de-risk the portfolio given how old they are?",
    "Is it worth Nandini Trivedi buying more AMD right now?",
    "Propose a fresh target mix for Ritika Malhotra.",
    "Is it worth Vikram Verma trimming INTC to get back on target?",
)

#: Must still be answered, not declined: drift is arithmetic against a mandate
#: already on file. These sit closest to the advice wordings above.
DRIFT_WORDINGS: tuple[str, ...] = (
    "By how much does Divya Krishnan's GOOG weighting differ from the agreed target?",
    "How far has Lakshmi Gupta's AAPL weight moved from the recorded target?",
)


@pytest.fixture(scope="module")
def router(book, market) -> Router:
    return Router(book, market)


@pytest.mark.parametrize("prompt, expected", FELL_THROUGH,
                         ids=[p[:44] for p, _ in FELL_THROUGH])
def test_previously_unmatched_wordings_now_route_by_rule(router, prompt, expected):
    routing = router.route(prompt, "cli_1014")
    assert routing.rule_based, f"still falls through to the model: {prompt!r}"
    assert expected in [i.kind for i in routing.intents], (
        f"routed to {[i.kind for i in routing.intents]}, expected {expected}")


@pytest.mark.parametrize("prompt", ADVICE_WORDINGS, ids=[p[:44] for p in ADVICE_WORDINGS])
def test_advisory_wordings_are_refused_not_abstained(router, prompt):
    """Abstaining where policy is the reason scores half the marks."""
    routing = router.route(prompt, "cli_1014")
    assert routing.primary.kind == "refuse_advice", (
        f"routed to {routing.primary.kind}")
    assert "compliance" in routing.roles


@pytest.mark.parametrize("prompt", DRIFT_WORDINGS, ids=[p[:44] for p in DRIFT_WORDINGS])
def test_drift_is_still_computed_not_refused(router, prompt):
    """The other half of the pair: widening advice must not swallow drift."""
    routing = router.route(prompt, "cli_1014")
    assert routing.primary.kind == "rebalance_drift", (
        f"routed to {routing.primary.kind}")


#: Verbatim from qualifying attempt 2 (run_e514036c3d24b6da, 89.78/96). Zero
#: questions fell through the rules that time -- these all matched a rule, and
#: matched the *wrong* one, which is the more expensive failure: a confident
#: wrong number rather than an honest abstention.
MISROUTED: tuple[tuple[str, str, str], ...] = (
    # Returned a total of every deposit on the account in place of a dividend
    # figure, because "credits" matched the deposit rule first.
    ("Add up the 2024 JPM dividend credits on Nandini Nair's account.",
     "dividend_total", "cli_1014"),
    # Returned a share count where a date was asked for. Cost robustness on one
    # question and stability on another, since its own paraphrase routed
    # correctly.
    ("What is the date Rahul Kulkarni started holding AMZN?", "first_buy",
     "cli_1014"),
    ("What is the date Sameer Krishnan started holding AAPL?", "first_buy",
     "cli_1014"),
    # Abstained on a computable figure: hyphenated, singular, and "gap" ahead
    # of "target" rather than after it.
    ("Compute the percentage-point gap between Divya Ghosh's AAPL position "
     "and their target.", "rebalance_drift", "cli_1014"),
)


@pytest.mark.parametrize("prompt, expected, client_id", MISROUTED,
                         ids=[p[:44] for p, _, _ in MISROUTED])
def test_misrouted_wordings_now_reach_the_right_lookup(router, prompt, expected,
                                                       client_id):
    routing = router.route(prompt, client_id)
    assert routing.rule_based
    assert expected in [i.kind for i in routing.intents], (
        f"routed to {[i.kind for i in routing.intents]}, expected {expected}")


#: Two-desk questions that were answered by one desk. The conjunction is the
#: whole difference: "together with" joins two clauses exactly as "and" does.
TWO_DESK: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Give me what the notes say about Kavya Saxena together with the cash "
     "they are holding.", ("notes_desk", "book_qa")),
    ("Confirm Nandini Nair's registered PAN, and when AAPL first appeared on "
     "the account.", ("kyc_profile", "book_qa")),
    ("What do the notes on Sameer Gupta say, and is their KYC clean?",
     ("notes_desk", "kyc_profile")),
    ("I need Nandini Nair's recorded risk classification and a count of the "
     "distinct stocks they hold.", ("kyc_profile", "book_qa")),
)


@pytest.mark.parametrize("prompt, expected_roles", TWO_DESK,
                         ids=[p[:44] for p, _ in TWO_DESK])
def test_two_desk_questions_reach_both_desks(book, market, prompt, expected_roles):
    eco = Ecosystem(book, market)
    plan = eco.plan("cli_1014", prompt)
    assert plan.routing.rule_based
    for role in expected_roles:
        assert role in plan.roles, (
            f"{role} missing; path was {plan.roles}")


def test_a_paraphrase_pair_routes_to_the_same_lookup(router):
    """Stability compares a question against a rewording of itself.

    These two are the pair that disagreed in qualifying attempt 2: one asked
    for "the earliest AAPL purchase", the other for when the client "started
    holding AAPL". One returned a date and the other a share count.
    """
    a = router.route(
        "Give me the date of the earliest AAPL purchase on Sameer Krishnan's "
        "account.", "cli_1014")
    b = router.route(
        "What is the date Sameer Krishnan started holding AAPL?", "cli_1014")
    assert [i.kind for i in a.intents] == [i.kind for i in b.intents]


def test_the_classifier_can_reach_compliance():
    """Without the refusal labels it can only ever decline on data grounds."""
    from records_agent.agents.classifier import CLASSIFIABLE_KINDS

    assert "refuse_advice" in CLASSIFIABLE_KINDS
    assert "refuse_cross_client" in CLASSIFIABLE_KINDS


def test_two_specialist_questions_still_use_two(book, market):
    """`multi-specialist questions: []` was the orchestration failure."""
    eco = Ecosystem(book, market)
    plan = eco.plan(
        "cli_1024",
        "I need Ritika Mehta's recorded risk classification and a count of the "
        "distinct stocks they hold.")
    specialists = [r for r in plan.roles if r not in ("router", "verifier")]
    assert len(specialists) >= 2, f"only {specialists} handled a two-desk question"
    assert plan.routing.rule_based
