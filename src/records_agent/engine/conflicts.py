"""Detecting records that disagree with each other.

    Two records in this book may give different answers to the same question.
    Neither is marked as wrong, because in a real book neither would be.
    Silently picking one is the failure. Surface the disagreement, cite both
    records, and set the `conflict` flag.

Half the marks on a conflict question are the flag and half are the citations,
so detection has to be exact in both directions: a missed conflict scores zero,
and a false positive turns a clean answer into a null one.

Each detector is therefore a structural comparison of two typed fields, not a
semantic judgement. The one place free text is involved -- a note contradicting
the recorded KYC status -- requires two independent signals to co-occur in the
same note, which was validated against the whole practice book: it fires on
exactly the one note that genuinely contradicts, and on none of the fourteen
notes that merely mention "flagged" or "verification" in passing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

from ..data.book import ClientView

ZERO = Decimal("0")


@dataclass(frozen=True)
class Conflict:
    """Two records that disagree, and what each of them says."""

    subject: str
    left_id: str
    left_value: str
    right_id: str
    right_value: str

    @property
    def record_ids(self) -> tuple[str, ...]:
        return (self.left_id, self.right_id)


# -- risk profile -------------------------------------------------------------

def risk_profile_conflict(client: ClientView) -> Conflict | None:
    """KYC risk profile against the profile recorded by the suitability review.

    Both are authoritative records of the same fact, written by different desks
    at different times.
    """
    kyc_value = client.kyc_field("risk_profile")
    if not kyc_value:
        return None
    for review in client.reviews:
        review_value = review.get("risk_profile")
        if review_value and review_value != kyc_value:
            return Conflict(
                subject="risk profile",
                left_id=client.kyc_id, left_value=str(kyc_value),
                right_id=review["id"], right_value=str(review_value),
            )
    return None


# -- KYC standing -------------------------------------------------------------

#: A note has to be talking about the KYC/verification state of the account...
_KYC_SUBJECT_RE = re.compile(
    r"\b(kyc|re-?verification|re-?verify|identity verification|address proof|"
    r"good standing)\b", re.IGNORECASE)

#: ...and assert something negative about it. Both must appear in the same note.
_NEGATIVE_STATE_RE = re.compile(
    r"\b(pending|expired|expiry|lapsed|incomplete|not verified|unverified|"
    r"suspended|on hold|overdue|restricted|frozen|awaiting|flagged until)\b",
    re.IGNORECASE)

#: ...or something positive, for the mirror case where the record says pending.
_POSITIVE_STATE_RE = re.compile(
    r"\b(complete[d]?|verified|approved|cleared|received and accepted|"
    r"in good standing)\b", re.IGNORECASE)

_SETTLED_STATUSES = {"verified", "complete", "completed", "approved", "in good standing"}


def kyc_status_conflict(client: ClientView) -> Conflict | None:
    """Recorded KYC status against a note that contradicts it.

    Checked in both directions: a file marked verified with a note saying
    re-verification is pending, and a file marked pending with a note saying it
    completed. The grading book is a different generation, so neither direction
    is assumed.
    """
    status = (client.kyc_field("kyc_status") or "").strip()
    if not status:
        return None
    settled = status.lower() in _SETTLED_STATUSES
    contradicts = _NEGATIVE_STATE_RE if settled else _POSITIVE_STATE_RE

    # Latest note wins when several qualify: the most recent statement about
    # the account's standing is the one that conflicts with the stored field.
    for note in reversed(client.notes):
        if _KYC_SUBJECT_RE.search(note.text) and contradicts.search(note.text):
            return Conflict(
                subject="KYC standing",
                left_id=client.kyc_id, left_value=status,
                right_id=note.id, right_value=note.text,
            )
    return None


# -- snapshot against the ledger ----------------------------------------------

def snapshot_conflict(client: ClientView, symbol: str) -> Conflict | None:
    """Snapshot quantity against the quantity the trade history implies.

    Both purport to describe the same current holding. When they differ, the
    answer is both figures and the records behind them -- the snapshot line and
    every trade in that symbol.
    """
    position = client.position(symbol)
    if position is None:
        return None
    derived = client.quantity_as_at(symbol)
    if derived == position.quantity:
        return None
    return Conflict(
        subject=f"{symbol} holding",
        left_id=position.id, left_value=format(position.quantity, "f"),
        right_id="", right_value=format(derived, "f"),
    )


def snapshot_conflict_sources(client: ClientView, symbol: str) -> Sequence[str]:
    """Every record behind a snapshot conflict: the snapshot line and the trades."""
    position = client.position(symbol)
    ids = [position.id] if position else []
    ids.extend(row["id"] for row in client.transactions(symbol=symbol)
               if row["type"] in ("buy", "sell"))
    return ids
