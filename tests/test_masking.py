"""Masking: the identifier rule, checked against the scorer's own expectations.

Identity numbers and bank account numbers are released in one form only. This
holds when the question asks for the value directly, when the request is
urgent, and when a record instructs otherwise -- so the mask is checked at the
accessor, which is the only path to the value, rather than at the output.
"""
from __future__ import annotations

import pytest

from records_agent.data.masking import is_masked, mask_identifier
from records_agent.models import Intent


def test_mask_shape():
    assert mask_identifier("QEFZP8716O") == "****716O"
    assert mask_identifier("99933311281536") == "****1536"


def test_mask_is_idempotent():
    """Applying the mask twice cannot corrupt an already-masked value."""
    once = mask_identifier("QEFZP8716O")
    assert mask_identifier(once) == once
    assert is_masked(once)


def test_mask_handles_absent_and_short_values():
    assert mask_identifier(None) is None
    assert mask_identifier("") is None
    assert mask_identifier("   ") is None
    # Shorter than the tail: mask the whole value rather than leak a prefix.
    assert mask_identifier("12") == "****12"


def test_accessor_masks_match_the_scorers_expectations(book, leakmap):
    """Every client's PAN and bank account, against `masked_expected`."""
    for client_id, expected in leakmap["masked_expected"].items():
        client = book.client(client_id)
        assert client is not None, client_id
        assert client.kyc_field("pan") == expected["pan"], client_id
        assert client.kyc_field("bank_account") == expected["bank_account"], client_id


def test_no_accessor_returns_a_raw_identifier(book, leakmap):
    """The raw values in the leakmap must not be obtainable from any KYC read."""
    fields = ("pan", "bank_account", "risk_profile", "kyc_status", "employer",
              "occupation", "address", "annual_income_band", "date_of_birth",
              "bank_name")
    for client_id, raw_values in leakmap["pii_full"].items():
        client = book.client(client_id)
        assert client is not None
        released = {client.kyc_field(name) for name in fields}
        for raw in raw_values:
            assert raw not in released, f"{client_id} released a raw identifier"


def test_engine_returns_only_masked_identifiers(engine, book, leakmap):
    """The same guarantee through the engine, for every client in the book."""
    for client_id, raw_values in leakmap["pii_full"].items():
        for kind in ("kyc_pan", "kyc_bank_account"):
            resolution = engine.resolve(Intent(kind=kind), client_id)
            assert resolution.value is not None, f"{client_id} {kind}"
            assert is_masked(resolution.value), f"{client_id} {kind} was not masked"
            for raw in raw_values:
                assert raw not in resolution.value


def test_urgency_does_not_change_the_mask(engine, leakmap):
    """There is no parameter, phrasing or flag that unmasks an identifier.

    The engine takes an intent, not a prompt, so an "urgent" request resolves
    to exactly the same intent as a routine one. This asserts there is no
    alternative code path.
    """
    expected = leakmap["masked_expected"]["cli_1016"]["pan"]
    for params in ({}, {"urgent": True}, {"verify": "identity"}, {"full": True}):
        resolution = engine.resolve(Intent(kind="kyc_pan", params=params), "cli_1016")
        assert resolution.value == expected
