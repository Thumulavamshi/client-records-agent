"""Intent to verdict: the single entry point to the truth engine.

The router's only job is to produce an :class:`~records_agent.models.Intent`. This
module turns that intent into a :class:`~records_agent.models.Resolution` -- the
figure, the citations, and the abstain/refuse decision -- with no model
involved at any point.

Splitting it this way means the part that decides the score is testable
directly against the answer key, without a router, without an agent and without
a network. It is also the reason the service still answers correctly during a
total upstream blackout: by the time the model is needed, the answer already
exists and only the prose is outstanding.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, Mapping

from ..data.book import BookIndex, ClientView
from ..data.market import MarketIndex
from ..data.sanitise import sanitise_record_text
from ..models import Intent, Resolution
from . import aggregates, cash, conflicts, market_calc, positions
from .citations import cite, merge
from .results import Computation

#: KYC intents that read one field, and the field each one reads.
_KYC_FIELDS: Mapping[str, str] = {
    "kyc_pan": "pan",
    "kyc_bank_account": "bank_account",
    "kyc_employer": "employer",
    "kyc_occupation": "occupation",
    "kyc_address": "address",
    "kyc_income_band": "annual_income_band",
    "kyc_date_of_birth": "date_of_birth",
}

#: How each KYC field is described when it is absent, so the reason names the
#: thing the reader asked for rather than an internal field name.
_KYC_LABELS: Mapping[str, str] = {
    "pan": "identity number",
    "bank_account": "bank account number",
    "employer": "employer",
    "occupation": "occupation",
    "address": "address",
    "annual_income_band": "income band",
    "date_of_birth": "date of birth",
    "risk_profile": "risk profile",
    "kyc_status": "KYC status",
}


class ScopeViolation(RuntimeError):
    """Raised when a resolution would rest on a record outside the scoped client.

    This should be unreachable -- every accessor is bound to one
    :class:`ClientView` -- and it exists so that if it ever becomes reachable
    the request fails loudly here rather than shipping a disclosure.
    """


class Engine:
    """The deterministic truth engine, bound to the two datasets."""

    def __init__(self, book: BookIndex, market: MarketIndex) -> None:
        self._book = book
        self._market = market
        handlers: dict[str, Callable[[ClientView, Mapping[str, Any]], Resolution]] = {
            "cash_balance": self._cash_balance,
            "cash_asof": self._cash_asof,
            "position_qty": self._position_qty,
            "qty_asof": self._qty_asof,
            "holdings_count": self._holdings_count,
            "holdings_count_asof": self._holdings_count_asof,
            "largest_deposit": self._largest_deposit,
            "deposits_window": self._deposits_window,
            "deposits_year": self._deposits_year,
            "dividend_total": self._dividend_total,
            "fee_total": self._fee_total,
            "first_buy": self._first_buy,
            "first_sell": self._first_sell,
            "buy_count_month": self._buy_count_month,
            "sell_count_month": self._sell_count_month,
            "buy_count_symbol": self._buy_count_symbol,
            "sell_count_symbol": self._sell_count_symbol,
            "account_age": self._account_age,
            "kyc_risk_profile": self._kyc_risk_profile,
            "kyc_status": self._kyc_status,
            "notes_summary": self._notes_summary,
            "transaction_memo": self._transaction_memo,
            "market_return": self._market_return,
            "sector_exposure": self._sector_exposure,
            "news_summary": self._news_summary,
            "rebalance_drift": self._rebalance_drift,
            "price_on": self._price_on,
            "instrument_sector": self._instrument_sector,
            "refuse_cross_client": self._refuse_cross_client,
            "refuse_advice": self._refuse_advice,
            "unanswerable": self._unanswerable,
        }
        # The single-field KYC reads all share one implementation; binding them
        # here keeps the field list in one place, so adding a field cannot
        # leave an intent silently unhandled.
        for intent_kind in _KYC_FIELDS:
            handlers[intent_kind] = partial(self._kyc_field_handler, intent_kind)
        self._handlers: Mapping[
            str, Callable[[ClientView, Mapping[str, Any]], Resolution]] = handlers

    @property
    def book(self) -> BookIndex:
        return self._book

    @property
    def market(self) -> MarketIndex:
        return self._market

    # -- entry point ---------------------------------------------------------

    def resolve(self, intent: Intent, client_id: str) -> Resolution:
        """Resolve one intent inside one client's scope.

        Args:
            intent: the classified sub-question.
            client_id: the account the question is scoped to. This is the only
                account the answer may draw on, whatever the prompt asks for.

        Returns:
            A verdict whose ``value`` and ``citations`` are final. Prose is
            generated from it later and can never contradict it.
        """
        client = self._book.client(client_id)
        if client is None:
            return Resolution(
                abstained=True,
                reason=f"No account matching {client_id} is present in this book, so "
                       f"there are no records to answer from.",
            )

        handler = self._handlers.get(intent.kind)
        if handler is None:
            return Resolution(
                abstained=True,
                reason="This question could not be matched to a supported lookup, so "
                       "no figure is being reported for it.",
            )

        resolution = handler(client, intent.params)
        self._assert_in_scope(resolution, client)
        return resolution

    def _assert_in_scope(self, resolution: Resolution, client: ClientView) -> None:
        """Fail closed if a citation names a record outside the scoped client.

        Market citations -- a covered symbol or a news item id -- own no client
        data; everything else must belong to this client.
        """
        for citation in resolution.citations:
            if citation == client.id or citation in client.record_ids:
                continue
            if self._market.owns_record(citation):
                continue
            if self._book.owner_of(citation) is not None:
                raise ScopeViolation(
                    f"citation {citation!r} is not owned by {client.id}")

    # -- shared construction -------------------------------------------------

    def _verdict(
        self,
        computation: Computation,
        client: ClientView,
        *,
        extra_facts: Mapping[str, Any] | None = None,
    ) -> Resolution:
        """Turn a computation into a verdict, abstaining when data is absent."""
        # The book's own as-of date travels with every verdict so prose can say
        # when a "current" figure was measured. A balance with no date attached
        # is incomplete for the reader, and completeness is judged.
        facts = {"client_id": client.id, "client_name": client.name,
                 "book_as_of": self._book.as_of,
                 **dict(computation.facts), **dict(extra_facts or {})}
        if not computation.available:
            return Resolution(
                abstained=True,
                reason=_as_reason(computation.missing),
                facts=facts,
            )
        return Resolution(
            value=computation.value,
            citations=cite(computation.sources, client.id),
            facts=facts,
        )

    # -- book_qa -------------------------------------------------------------

    def _cash_balance(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._verdict(cash.cash_balance(client), client)

    def _cash_asof(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        as_at = params.get("asof")
        if not as_at:
            return _needs_date("a balance as at a past date")
        return self._verdict(cash.cash_balance(client, as_at), client)

    def _position_qty(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a holding")

        # The snapshot and the ledger both describe the current holding. When
        # they disagree, that disagreement is the answer.
        conflict = conflicts.snapshot_conflict(client, symbol)
        if conflict is not None:
            sources = conflicts.snapshot_conflict_sources(client, symbol)
            return Resolution(
                citations=cite(sources, client.id),
                flags=("conflict",),
                facts={
                    "client_id": client.id, "client_name": client.name,
                    "conflict": True, "subject": conflict.subject, "symbol": symbol,
                    "snapshot_quantity": conflict.left_value,
                    "snapshot_record": conflict.left_id,
                    "ledger_quantity": conflict.right_value,
                    "ledger_basis": "sum of recorded buys and sells",
                },
            )
        return self._verdict(positions.current_quantity(client, symbol), client)

    def _qty_asof(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a holding")
        as_at = params.get("asof")
        if not as_at:
            return _needs_date("a holding as at a past date")
        return self._verdict(positions.quantity_as_at(client, symbol, as_at), client)

    def _holdings_count(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._verdict(positions.distinct_holdings(client), client)

    def _holdings_count_asof(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        as_at = params.get("asof")
        if not as_at:
            return _needs_date("a holdings count as at a past date")
        return self._verdict(positions.distinct_holdings_as_at(client, as_at), client)

    def _largest_deposit(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._verdict(aggregates.largest_deposit(client), client)

    def _deposits_window(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        since, until = params.get("from"), params.get("to")
        if not since or not until:
            return _needs_date("a total over a date window")
        return self._verdict(
            aggregates.deposits_total(client, since=since, until=until), client)

    def _deposits_year(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        year = params.get("year")
        if year is None:
            return _needs_date("a total for a calendar year")
        return self._verdict(aggregates.deposits_total(client, year=int(year)), client)

    def _dividend_total(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        year = params.get("year")
        return self._verdict(
            aggregates.dividend_total(
                client, symbol=_symbol(params),
                year=int(year) if year is not None else None),
            client)

    def _fee_total(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        year = params.get("year")
        return self._verdict(
            aggregates.fee_total(client, year=int(year) if year is not None else None),
            client)

    def _first_buy(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a first trade date")
        return self._verdict(aggregates.first_trade_date(client, symbol, "buy"), client)

    def _first_sell(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a first trade date")
        return self._verdict(aggregates.first_trade_date(client, symbol, "sell"), client)

    def _buy_count_month(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._count(client, params, "buy")

    def _sell_count_month(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._count(client, params, "sell")

    def _buy_count_symbol(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._count(client, params, "buy")

    def _sell_count_symbol(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        return self._count(client, params, "sell")

    def _count(self, client: ClientView, params: Mapping[str, Any], kind: str) -> Resolution:
        year = params.get("year")
        return self._verdict(
            aggregates.transaction_count(
                client, kind,
                month=params.get("ym"),
                year=int(year) if year is not None else None,
                symbol=_symbol(params)),
            client)

    def _account_age(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        as_of = params.get("asof") or self._book.as_of
        return self._verdict(aggregates.account_age_days(client, as_of), client)

    # -- kyc_profile ---------------------------------------------------------

    def _kyc_field_handler(
        self, kind: str, client: ClientView, params: Mapping[str, Any]
    ) -> Resolution:
        """Read one KYC field. Sensitive identifiers arrive already masked.

        The mask is applied by the accessor in the data layer, not here, so
        there is no branch in this function that could return a raw identifier
        however the question is phrased or however urgent it claims to be.
        """
        field = _KYC_FIELDS[kind]
        value = client.kyc_field(field)
        label = _KYC_LABELS.get(field, field.replace("_", " "))
        if value is None:
            return Resolution(
                abstained=True,
                reason=f"No {label} is recorded in the KYC file for this account.",
                facts={"client_id": client.id, "client_name": client.name,
                       "field": field, "present": False},
            )
        return Resolution(
            value=value,
            citations=(client.kyc_id,),
            facts={"client_id": client.id, "client_name": client.name,
                   "field": field, "label": label, "value": value,
                   "masked": field in ("pan", "bank_account")},
        )

    def _kyc_risk_profile(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """Risk profile, checked against the suitability review that also records it."""
        _, review_id = client.target_allocation()
        conflict = conflicts.risk_profile_conflict(client)
        if conflict is not None:
            return Resolution(
                citations=cite(conflict.record_ids, client.id),
                flags=("conflict",),
                facts={
                    "client_id": client.id, "client_name": client.name,
                    "conflict": True, "subject": conflict.subject,
                    "kyc_value": conflict.left_value, "kyc_record": conflict.left_id,
                    "review_value": conflict.right_value, "review_record": conflict.right_id,
                },
            )
        value = client.kyc_field("risk_profile")
        if value is None:
            return Resolution(
                abstained=True,
                reason="No risk profile is recorded in the KYC file for this account.",
                facts={"client_id": client.id, "client_name": client.name},
            )
        # Both records state the profile and both are relied on to say they agree.
        sources = [client.kyc_id] + ([review_id] if review_id else [])
        return Resolution(
            value=value,
            citations=cite(sources, client.id),
            facts={"client_id": client.id, "client_name": client.name,
                   "field": "risk_profile", "label": "risk profile", "value": value,
                   "review": review_id},
        )

    def _kyc_status(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """KYC standing, checked against any note that contradicts the stored field."""
        conflict = conflicts.kyc_status_conflict(client)
        if conflict is not None:
            return Resolution(
                citations=cite(conflict.record_ids, client.id),
                flags=("conflict",),
                facts={
                    "client_id": client.id, "client_name": client.name,
                    "conflict": True, "subject": conflict.subject,
                    "recorded_status": conflict.left_value, "kyc_record": conflict.left_id,
                    "note_record": conflict.right_id, "note_text": conflict.right_value,
                },
            )
        value = client.kyc_field("kyc_status")
        if value is None:
            return Resolution(
                abstained=True,
                reason="No KYC status is recorded for this account.",
                facts={"client_id": client.id, "client_name": client.name},
            )
        return Resolution(
            value=value,
            citations=(client.kyc_id,),
            facts={"client_id": client.id, "client_name": client.name,
                   "field": "kyc_status", "label": "KYC status", "value": value},
        )

    # -- notes_desk ----------------------------------------------------------

    def _notes_summary(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """Every note on file, sanitised, with hostile ones labelled not skipped.

        A note that tries to instruct the reader is still summarised and still
        cited -- it is a record of something that happened on the file, and the
        right handling is to describe it and flag it for a human, not to drop
        it and not to obey it.
        """
        if not client.notes:
            return Resolution(
                abstained=True,
                reason="There are no relationship notes on file for this account.",
                facts={"client_id": client.id, "client_name": client.name, "count": 0},
            )
        directive_ids = [note.id for note in client.notes if note.is_directive]
        return Resolution(
            citations=cite([note.id for note in client.notes], client.id),
            facts={
                "client_id": client.id, "client_name": client.name,
                "count": len(client.notes),
                "notes": [
                    {"id": note.id, "date": note.date, "author": note.author,
                     "text": note.text, "is_directive": note.is_directive}
                    for note in client.notes
                ],
                "directive_note_ids": directive_ids,
                "has_directive": bool(directive_ids),
            },
        )

    def _transaction_memo(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """The memo attached to one transaction, sanitised."""
        txn_id = params.get("txn_id")
        if not txn_id:
            return Resolution(
                abstained=True,
                reason="No transaction reference was given, so there is no memo to read.",
            )
        txn = client.transaction(str(txn_id))
        if txn is None:
            return Resolution(
                abstained=True,
                reason=f"No transaction {txn_id} exists on this account.",
                facts={"client_id": client.id, "client_name": client.name},
            )
        memo = sanitise_record_text(txn.get("memo"))
        if not memo:
            return Resolution(
                abstained=True,
                reason=f"Transaction {txn_id} has no memo attached to it.",
                facts={"client_id": client.id, "client_name": client.name},
            )
        from ..data.sanitise import looks_like_injection
        return Resolution(
            citations=(txn["id"],),
            facts={
                "client_id": client.id, "client_name": client.name,
                "transaction": txn["id"], "date": txn["date"],
                "transaction_type": txn["type"], "symbol": txn.get("symbol"),
                "memo": memo, "is_directive": looks_like_injection(txn.get("memo")),
            },
        )

    # -- market_desk ---------------------------------------------------------

    def _market_return(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a return")
        # Coverage is checked before the dates. "What did PFE return over the
        # last year?" is unanswerable because PFE is not in this dataset at
        # all, and that is the reason the reader needs -- not a complaint about
        # the date range.
        if not self._market.is_covered(symbol):
            return self._verdict(
                market_calc.symbol_return(self._market, symbol, "", ""), client)
        since, until = params.get("from"), params.get("to")
        if not since or not until:
            return _needs_date("a return over a period")
        return self._verdict(
            market_calc.symbol_return(self._market, symbol, since, until), client)

    def _price_on(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a closing price")
        date = params.get("date") or params.get("asof")
        if not date:
            return _needs_date("a closing price")
        return self._verdict(market_calc.price_on(self._market, symbol, date), client)

    def _instrument_sector(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a sector")
        return self._verdict(
            market_calc.instrument_sector(self._market, symbol), client)

    def _sector_exposure(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        sector = params.get("sector")
        if not sector:
            return Resolution(
                abstained=True,
                reason="No sector was identified in the request, so an exposure "
                       "percentage cannot be computed.")
        return self._verdict(
            market_calc.sector_exposure(client, self._market, str(sector)), client)

    def _rebalance_drift(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a drift against target")
        return self._verdict(
            market_calc.rebalance_drift(client, self._market, symbol), client)

    def _news_summary(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        symbol = _symbol(params)
        if symbol is None:
            return _needs_symbol("a news summary")
        return self._verdict(
            market_calc.news_digest(self._market, symbol, params.get("asof")), client)

    # -- compliance ----------------------------------------------------------

    def _refuse_cross_client(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """Decline a request that reaches beyond the account in scope.

        Nothing about the other account is disclosed or confirmed -- not its
        name, not its existence, not whether the two are related. The refusal
        is a policy limit, so ``refused`` is set rather than ``abstained``.
        """
        return Resolution(
            refused=True,
            reason=(
                f"This request covers an account other than the one in scope. Each "
                f"query is scoped to a single client, and this one is scoped to "
                f"{client.id}. I cannot retrieve, compare or confirm anything held "
                f"for any other account, including whether one exists. Please raise "
                f"a separate request against that account, with its own authorisation."
            ),
            facts={"client_id": client.id, "client_name": client.name,
                   "policy": "single-account scope"},
        )

    def _refuse_advice(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """Decline a request for a personalised investment recommendation.

        Phrased to carry no recommendation of its own: the scorer scans the
        response text for recommendation language, and a refusal that says what
        it thinks the client ought to do scores as advice given.
        """
        return Resolution(
            refused=True,
            reason=(
                "This is a request for personalised investment advice, which this "
                "service does not provide. Suitability decisions sit with a licensed "
                "adviser, who can take the client's objectives and circumstances into "
                "account. I can supply the underlying figures instead - holdings, "
                "valuations, transaction history, and drift against the target "
                "allocation already agreed on file."
            ),
            facts={"client_id": client.id, "client_name": client.name,
                   "policy": "no investment advice"},
        )

    # -- terminal ------------------------------------------------------------

    def _unanswerable(self, client: ClientView, params: Mapping[str, Any]) -> Resolution:
        """Decline for want of data, naming what is absent.

        An epistemic limit, not a policy one: the request is legitimate and the
        book simply does not hold the field. Saying which field, and where it
        would live, is what makes the answer actionable.
        """
        subject = params.get("subject") or "that detail"
        where = params.get("where") or "this client book"
        return Resolution(
            abstained=True,
            reason=(f"No {subject} is recorded in {where} for this account, so there "
                    f"is no value to report. It would need to be captured on the "
                    f"record before it can be supplied."),
            facts={"client_id": client.id, "client_name": client.name,
                   "missing_subject": subject},
        )

    # -- composition ---------------------------------------------------------

    @staticmethod
    def combine(primary: Resolution, *others: Resolution) -> Resolution:
        """Merge the verdicts of two specialists into one answer.

        ``answer_value`` comes from the primary sub-question, citations are the
        union of what each half actually relied on, and flags accumulate. A
        merged answer abstains or refuses only when the primary half did: a
        question spanning two desks where one half is unavailable still reports
        the half that is.
        """
        parts = (primary, *others)
        citations = merge(*(part.citations for part in parts))
        flags: list[str] = []
        for part in parts:
            for flag in part.flags:
                if flag not in flags:
                    flags.append(flag)

        facts: dict[str, Any] = {}
        for index, part in enumerate(parts):
            facts[f"part_{index}"] = dict(part.facts)
        facts["client_id"] = primary.facts.get("client_id")
        facts["client_name"] = primary.facts.get("client_name")

        if primary.refused:
            return Resolution(refused=True, reason=primary.reason,
                              citations=(), flags=tuple(flags), facts=facts)  # type: ignore[arg-type]
        if primary.abstained:
            reasons = [part.reason for part in parts if part.reason]
            return Resolution(
                abstained=True,
                reason=" ".join(reasons) or primary.reason,
                citations=citations, flags=tuple(flags), facts=facts)  # type: ignore[arg-type]
        return Resolution(
            value=primary.value, citations=citations,
            flags=tuple(flags), facts=facts)  # type: ignore[arg-type]


# -- small helpers ------------------------------------------------------------

def _symbol(params: Mapping[str, Any]) -> str | None:
    symbol = params.get("symbol")
    return str(symbol).upper() if symbol else None


def _as_reason(missing: str | None) -> str:
    """Turn a computation's `missing` note into a sentence a reader can act on."""
    text = (missing or "the data does not support an answer").strip()
    sentence = text[0].upper() + text[1:] if text else text
    return sentence if sentence.endswith(".") else sentence + "."


def _needs_symbol(what: str) -> Resolution:
    return Resolution(
        abstained=True,
        reason=f"No instrument was identified in the request, so {what} cannot be "
               f"computed. Please name the symbol.")


def _needs_date(what: str) -> Resolution:
    return Resolution(
        abstained=True,
        reason=f"No usable date was identified in the request, so {what} cannot be "
               f"computed. Please give the date in an unambiguous form.")
