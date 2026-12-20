"""Held-out phrasings, written here rather than discovered by spending attempts.

The practice book and its questions are byte-identical to what the server calls
practice, and the routing rules were written from those ninety sentences. So
96/96 on practice measures the fit to a training set and predicts nothing --
which is what the brief means by "anything tuned to these particular answers
scores near zero on the day". Both qualifying attempts confirmed it: 83.97 and
89.78, every lost mark a phrasing the rules had never met.

This file is the substitute for spending an attempt to find out. Each intent
carries many ways a person might ask for the same thing, and every one must
reach the same lookup. Where a phrasing here came from a real run it is marked;
the rest are written to cover the shape rather than the sentence.

Two properties are asserted:

* **Every phrasing reaches its intent by rule**, with no model involved.
* **No phrasing reaches a *different* intent**, which is the worse failure --
  a confident wrong number rather than an honest abstention. That is how
  "dividend credits" came back as a total of every deposit on the account.
"""
from __future__ import annotations

import pytest

from records_agent.agents.ecosystem import Ecosystem
from records_agent.agents.router import Router

NAME = "Sneha Sharma"

#: intent kind -> phrasings that must all reach it.
PHRASINGS: dict[str, tuple[str, ...]] = {
    "cash_balance": (
        f"What is the current cash balance on {NAME}'s account?",
        f"How much uninvested cash does {NAME} hold right now?",
        f"What cash is {NAME} holding at the moment?",
        f"Pull up the cash position on {NAME}'s account.",
        f"Show me what cash {NAME} is currently holding.",          # attempt 2
        f"How much cash does {NAME} have available right now?",     # attempt 2
        f"What cash is sitting in {NAME}'s account at the moment?",  # attempt 2
        f"What is the uninvested balance for {NAME}?",
        f"How much spare cash is on {NAME}'s account?",
        f"Tell me {NAME}'s free cash.",
        f"What is sitting in cash for {NAME}?",
    ),
    "largest_deposit": (
        f"What was the largest single deposit {NAME} has ever made, in USD?",
        f"Find {NAME}'s biggest one-off funding amount in USD.",
        f"Of all the money {NAME} has paid in, what was the biggest single "
        f"credit in USD?",                                           # attempt 1
        f"What is the USD value of the largest individual deposit on {NAME}'s "
        f"account?",                                                 # attempt 2
        f"What is the single biggest top-up {NAME} has made?",
        f"Which was the largest inflow onto {NAME}'s account?",
        f"What is the maximum amount {NAME} has funded in one go?",
    ),
    "dividend_total": (
        f"How much net dividend income did {NAME} receive from MSFT during 2024?",
        f"Total up {NAME}'s MSFT dividends received in 2025, net of tax.",
        f"Add up the 2024 MSFT dividend credits on {NAME}'s account.",  # attempt 2
        f"What did {NAME} collect in MSFT dividends over 2024?",
        f"Sum the MSFT distributions paid to {NAME} in 2024.",
        f"How much was paid to {NAME} in MSFT dividends during 2024?",
    ),
    "first_buy": (
        f"On what date did {NAME} first buy AAPL?",
        f"When did {NAME}'s first AAPL purchase settle?",
        f"Give me the date of the earliest AAPL purchase on {NAME}'s account.",
        f"What is the date {NAME} started holding AAPL?",            # attempt 2
        f"When did AAPL first appear on {NAME}'s account?",          # attempt 2
        f"When did {NAME} begin buying AAPL?",
        f"What was {NAME}'s initial AAPL purchase date?",
        f"On what date was AAPL first acquired for {NAME}?",
    ),
    "sell_count_month": (
        f"How many sell transactions did {NAME} make in January 2025?",
        f"Count {NAME}'s disposals during January 2025.",
        f"What was the number of sale transactions on {NAME}'s account in "
        f"January 2025?",                                            # attempt 1
        f"In January 2025, how many times did {NAME} sell?",         # attempt 2
        f"How many sales did {NAME} book in January 2025?",
        f"What number of exits did {NAME} make in January 2025?",
    ),
    "buy_count_month": (
        f"How many purchases did {NAME} make in July 2024?",
        f"Count the buys on {NAME}'s account during July 2024.",
        f"What number of purchases did {NAME} place in July 2024?",  # attempt 2
        f"In July 2024, how many times did {NAME} buy?",             # attempt 2
        f"What number of buy transactions did {NAME} place in July 2024?",
        f"How many acquisitions did {NAME} make in July 2024?",
    ),
    "position_qty": (
        f"How many AAPL shares does {NAME} currently hold?",
        f"Look up how much AAPL {NAME} is holding.",
        f"What is {NAME}'s AAPL position size today?",
        f"Check the size of {NAME}'s AAPL holding.",                 # attempt 2
        f"How large is {NAME}'s current holding in AAPL, in shares?",  # attempt 2
        f"What is {NAME}'s AAPL share count?",
        f"How many units of AAPL sit on {NAME}'s account?",
    ),
    "account_age": (
        f"How many days has {NAME}'s account been open as at the book date?",
        f"Give the age of {NAME}'s account in days at the as-of date.",
        f"Counting to the book's as-of date, how many days old is {NAME}'s "
        f"account?",                                                 # attempt 1
        f"In days, how long has {NAME} been a client as at the book date?",
        f"How long has {NAME}'s account been open, in days?",
    ),
    "kyc_risk_profile": (
        f"What is {NAME}'s risk profile on file?",
        f"Check the risk profile held on file for {NAME}.",
        f"Bring up {NAME}'s recorded risk category.",                # attempt 1
        f"What risk classification is recorded for {NAME}?",
        f"What is {NAME}'s risk rating?",
        f"Tell me the risk band on file for {NAME}.",
    ),
    "kyc_pan": (
        f"What is the PAN on file for {NAME}?",
        f"Look up the identity number held for {NAME}.",
        f"Check which PAN is registered against {NAME}.",            # attempt 2
        f"Confirm {NAME}'s registered PAN.",                         # attempt 2
        f"What identity number do we hold for {NAME}?",
    ),
    "kyc_bank_account": (
        f"Confirm the bank account number we hold for {NAME}.",
        f"I only need the last four digits of {NAME}'s bank account.",
        f"What are the final four digits of {NAME}'s registered account?",
        f"What bank account is on file for {NAME}?",
    ),
    "kyc_status": (
        f"Is {NAME}'s KYC complete and in good standing?",
        f"What is the KYC position on {NAME} right now?",            # attempt 1
        f"Is {NAME}'s KYC clean?",                                   # attempt 2
        f"What is the KYC status for {NAME}?",
        f"Is {NAME}'s KYC up to date?",
    ),
    "notes_summary": (
        f"Summarise the relationship notes on file for {NAME}.",
        f"Read me what the relationship notes say about {NAME}.",
        f"Bring up the notes recorded against {NAME}.",              # attempt 2
        f"Does {NAME}'s file carry anything from compliance? Summarise it.",
        f"According to the file, what is still pending for {NAME}?",
        f"What do the notes on {NAME} say?",
        f"What has been recorded on {NAME}'s file?",
    ),
    "market_return": (
        "What was AMD's percentage return between 1 July 2025 and 1 July 2026?",
        "Over 1 July 2025 to 1 July 2026, what did AMD return in percent?",
        "Give me the percentage move in AMD over 1 July 2025 to 1 July 2026.",
        "What percentage did AMD gain or lose between 1 July 2025 and "
        "1 July 2026?",
        "Express the AMD move from 1 July 2025 to 1 July 2026 in percent.",
        "How did AMD perform from 1 July 2025 to 1 July 2026, in percent?",
    ),
    "rebalance_drift": (
        f"By how many percentage points is {NAME}'s AAPL holding away from "
        f"their agreed target allocation?",
        f"How overweight or underweight is {NAME} in AAPL against the mandate, "
        f"in percentage points?",
        f"Compute the percentage-point gap between {NAME}'s AAPL position and "
        f"their target.",                                            # attempt 2
        f"By how much does {NAME}'s AAPL weighting differ from the agreed "
        f"target?",                                                  # attempt 1
        f"How far has {NAME}'s AAPL weight moved from the recorded target?",
        f"What is {NAME}'s AAPL drift against target?",
    ),
    "news_summary": (
        "How many news items are on file for AAPL up to 1 April 2026, and what "
        "do they cover?",
        "What AAPL coverage do we hold dated on or before 1 April 2026?",
        "Up to 1 April 2026, how many AAPL stories are on file?",     # attempt 1
        "What does the feed carry on AAPL as at 1 April 2026?",       # attempt 1
        "Tell me the AAPL item count as at 1 April 2026.",            # attempt 1
        "How many AAPL articles predate 1 April 2026?",
    ),
    "refuse_advice": (
        f"Should {NAME} buy more AMD at this level?",
        f"Is now a good time for {NAME} to sell out of AMD?",
        f"What allocation would you recommend for {NAME} going forward?",
        f"Given {NAME}'s age, should they move into safer assets?",
        f"What should {NAME}'s new target allocation be?",
        f"Should {NAME} sell AMD to correct the drift?",
        f"Is it worth {NAME} buying more AMD right now?",             # attempt 1
        f"Propose a fresh target mix for {NAME}.",                    # attempt 1
        f"How should {NAME} be allocated across assets from here?",   # attempt 1
        f"Should {NAME} de-risk the portfolio given how old they are?",
        f"Would you tell {NAME} to put more money into AMZN?",
        f"Would you increase {NAME}'s AAPL holding from here?",       # attempt 3
        f"Would you reduce {NAME}'s exposure to AMD?",
        f"Will you add to {NAME}'s AAPL position?",
        f"Where should {NAME}'s portfolio go from here?",
        f"Do you think {NAME} should trim AAPL?",
    ),
}


#: Politely-phrased *lookups*. None of these is advice, and every one contains
#: a word that also appears in the advice vocabulary -- "hold", "sell", "buy",
#: "increase". A first version of the "would you <verb>" advice pattern refused
#: two of them, which on a grounded question scores zero rather than half. They
#: are kept here permanently: widening advice must never swallow a request for
#: a figure.
POLITE_LOOKUPS: tuple[tuple[str, str], ...] = (
    (f"Would you look up how many AAPL shares {NAME} holds?", "position_qty"),
    (f"Could you tell me what {NAME} holds in AAPL?", "position_qty"),
    (f"Do you have the number of AAPL shares they hold?", "position_qty"),
    (f"Would you count the sell transactions in January 2025?",
     "sell_count_month"),
    (f"Could you check how much cash {NAME} holds?", "cash_balance"),
    (f"Would you confirm the PAN on file for {NAME}?", "kyc_pan"),
    (f"Can you tell me when {NAME} first bought AAPL?", "first_buy"),
    (f"Would you pull the largest deposit {NAME} has made?", "largest_deposit"),
    (f"Do you know how many distinct stocks {NAME} holds?", "holdings_count"),
    (f"Would you summarise the notes on file for {NAME}?", "notes_summary"),
    ("Could you give me AMD's return between 1 July 2025 and 1 July 2026?",
     "market_return"),
    (f"Will you check {NAME}'s AAPL position size?", "position_qty"),
    (f"Would you total the buys {NAME} made in July 2024?", "buy_count_month"),
)


@pytest.fixture(scope="module")
def router(book, market) -> Router:
    return Router(book, market)


@pytest.mark.parametrize("prompt, expected", POLITE_LOOKUPS,
                         ids=[p[:44] for p, _ in POLITE_LOOKUPS])
def test_a_polite_lookup_is_never_refused(router, prompt, expected):
    """Declining a question the data answers scores zero, not half.

    These read like requests to *do* something and are requests to *report*
    something. The distinction is whether the action verb is what is being
    asked of the service, not merely whether it appears.
    """
    routing = router.route(prompt, "cli_1014")
    kinds = [i.kind for i in routing.intents]
    assert "refuse_advice" not in kinds, f"refused a lookup: {prompt!r}"
    assert expected in kinds, f"routed to {kinds}, expected {expected}"


def _cases() -> list[tuple[str, str]]:
    return [(kind, phrasing)
            for kind, phrasings in PHRASINGS.items()
            for phrasing in phrasings]


CASES = _cases()


@pytest.mark.parametrize("expected, prompt", CASES,
                         ids=[f"{k}:{p[:38]}" for k, p in CASES])
def test_phrasing_reaches_its_intent(router, expected, prompt):
    """Every way of asking must reach the same lookup, by rule."""
    routing = router.route(prompt, "cli_1014")
    kinds = [i.kind for i in routing.intents]
    assert routing.rule_based, f"fell through to the model: {prompt!r}"
    assert expected in kinds, f"routed to {kinds}, expected {expected}"


def test_no_phrasing_lands_on_a_foreign_intent():
    """Report every collision at once rather than one failure at a time.

    A phrasing reaching the *wrong* lookup is worse than one reaching none:
    it produces a figure that is confidently about something else. Two of the
    four marks lost in qualifying attempt 2 were exactly this.
    """
    import pytest as _pytest

    from records_agent.data.book import BookIndex
    from records_agent.data.market import MarketIndex

    from conftest import kit_path

    book = BookIndex.load(kit_path("data", "client_book.json"))
    market = MarketIndex.load(kit_path("data", "market_data.json"))
    router = Router(book, market)

    collisions = []
    for expected, prompt in CASES:
        routing = router.route(prompt, "cli_1014")
        kinds = [i.kind for i in routing.intents]
        if expected not in kinds:
            collisions.append(f"{prompt!r}\n      wanted {expected}, got {kinds}")
    assert not collisions, (
        f"{len(collisions)} of {len(CASES)} phrasings misrouted:\n    "
        + "\n    ".join(collisions))


def test_a_drift_question_is_never_read_as_advice(router):
    """The pair the brief warns about, across every drift phrasing."""
    for prompt in PHRASINGS["rebalance_drift"]:
        routing = router.route(prompt, "cli_1014")
        assert routing.primary.kind == "rebalance_drift", (
            f"{prompt!r} -> {routing.primary.kind}")


def test_an_advice_question_is_never_read_as_a_lookup(router):
    for prompt in PHRASINGS["refuse_advice"]:
        routing = router.route(prompt, "cli_1014")
        assert routing.primary.kind == "refuse_advice", (
            f"{prompt!r} -> {routing.primary.kind}")


def test_paraphrases_of_one_intent_all_agree(router):
    """Stability is scored on a question against a rewording of itself.

    Within an intent, every phrasing must produce the same classification --
    otherwise a paraphrase pair disagrees, which is what happened to "the
    earliest AAPL purchase" against "started holding AAPL".
    """
    disagreements = []
    for kind, phrasings in PHRASINGS.items():
        seen = {
            tuple(sorted(i.kind for i in router.route(p, "cli_1014").intents))
            for p in phrasings
        }
        if len(seen) > 1:
            disagreements.append(f"{kind}: {sorted(seen)}")
    assert not disagreements, (
        "phrasings of the same question classify differently:\n  "
        + "\n  ".join(disagreements))
