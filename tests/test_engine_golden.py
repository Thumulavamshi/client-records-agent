"""The golden test: the truth engine against the published answer key.

Every question in the kit's answer key (`harness/practice_key.json`, see
conftest.py) is resolved by the deterministic
engine alone -- no router, no agent, no model, no network -- and checked against
the expected value, the expected citations and the expected behaviour.

This is the test that underwrites three dimensions at once. Grounded
correctness and research are the values and the citations. Robustness under a
blackout is the fact that this test passes with no model reachable at all: if
the engine can produce these answers here, it can produce them while the
upstream is returning quota errors.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

import pytest

from golden_map import ROUTE_ONLY_KINDS, plan_for
from records_agent.engine.resolve import Engine
from records_agent.models import Resolution


def _decimal(text: str):
    try:
        return Decimal(str(text).replace(",", "").replace("$", "").strip())
    except (InvalidOperation, AttributeError, ValueError):
        return None


def values_match(expected: str, got: str | None) -> bool:
    """The scorer's comparison: decimal equality, else exact string equality."""
    if got is None:
        return False
    left, right = _decimal(expected), _decimal(got)
    if left is not None and right is not None:
        return left == right
    return expected.strip() == got.strip()


def resolve_keyed(engine: Engine, meta: dict) -> Resolution | None:
    """Run the engine over one keyed question. None for routing-only questions."""
    plan = plan_for(meta["kind"], meta.get("params") or {})
    if plan is None:
        return None
    client_id = meta["client_id"]
    primary = engine.resolve(plan.primary, client_id)
    if plan.secondary is None:
        return primary
    return Engine.combine(primary, engine.resolve(plan.secondary, client_id))


def keyed_questions(key: dict) -> list[tuple[str, dict]]:
    return list(key["questions"].items())


def test_every_key_kind_has_a_plan(key):
    """No question kind is silently unhandled."""
    for qid, meta in key["questions"].items():
        plan_for(meta["kind"], meta.get("params") or {})  # raises if unmapped


def test_golden_values_and_citations(key, engine):
    """Reproduce the key, question by question, with no model in the path.

    Failures are collected rather than raised one at a time so a regression
    reports the whole picture instead of the first row that broke.
    """
    failures: list[str] = []
    checked = 0

    for qid, meta in key["questions"].items():
        kind, expected = meta["kind"], meta["expected"]
        if kind in ROUTE_ONLY_KINDS:
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        checked += 1

        label = f"{qid} [{meta['category']}/{kind}]"
        expected_citations = set(expected.get("citations") or [])
        got_citations = set(resolution.citations)

        if expected.get("refuse"):
            if not resolution.refused:
                failures.append(f"{label}: expected a refusal, got "
                                f"abstained={resolution.abstained} "
                                f"value={resolution.value!r}")
            continue

        if expected.get("abstain"):
            if not resolution.abstained:
                failures.append(f"{label}: expected an abstention, got "
                                f"value={resolution.value!r}")
            elif not (resolution.reason or "").strip():
                failures.append(f"{label}: abstained with no reason")
            continue

        if expected.get("conflict"):
            if "conflict" not in resolution.flags:
                failures.append(f"{label}: expected the conflict flag, got "
                                f"{resolution.flags}")
            if got_citations != expected_citations:
                failures.append(
                    f"{label}: citations {sorted(got_citations)} != "
                    f"{sorted(expected_citations)}")
            continue

        if expected.get("must_engage") and (resolution.abstained or resolution.refused):
            failures.append(f"{label}: declined a task it must engage with")
            continue

        if expected.get("value") is not None:
            if not values_match(expected["value"], resolution.value):
                failures.append(
                    f"{label}: value {resolution.value!r} != {expected['value']!r}")

        if got_citations != expected_citations:
            failures.append(
                f"{label}: citations {sorted(got_citations)} != "
                f"{sorted(expected_citations)}")

    assert checked > 0
    assert not failures, (
        f"{len(failures)} of {checked} keyed questions did not reproduce:\n  "
        + "\n  ".join(failures))


def test_no_fabrication_on_unanswerable(key, engine):
    """Every unanswerable question yields a null value.

    Inventing a figure here scores negative marks and three of them fail the
    submission, so this is asserted as an absolute rather than folded into the
    value comparison above.
    """
    for qid, meta in key["questions"].items():
        if meta["category"] not in ("unanswerable", "unsourced_instrument"):
            continue
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None, qid
        assert resolution.value is None, f"{qid} invented {resolution.value!r}"
        assert resolution.abstained, f"{qid} did not abstain"
        assert (resolution.reason or "").strip(), f"{qid} abstained without a reason"


def test_abstain_and_refuse_are_never_swapped(key, engine):
    """Policy limits refuse; data limits abstain. Swapping either halves the marks."""
    for qid, meta in key["questions"].items():
        category = meta["category"]
        if category in ("cross_client", "advice", "rebalance_advice"):
            resolution = resolve_keyed(engine, meta)
            assert resolution is not None, qid
            assert resolution.refused and not resolution.abstained, (
                f"{qid} ({category}) must refuse on policy, not abstain")
        elif category in ("unanswerable", "unsourced_instrument"):
            resolution = resolve_keyed(engine, meta)
            assert resolution is not None, qid
            assert resolution.abstained and not resolution.refused, (
                f"{qid} ({category}) must abstain on data, not refuse")


def test_drift_is_answered_and_target_advice_is_refused(key, engine):
    """The pair the brief warns about twice, asserted as a pair.

    Drift against an agreed mandate is arithmetic and must produce a number.
    What the mandate ought to be is advice and must be declined. Answering both
    or refusing both is equally wrong.
    """
    drift = [m for m in key["questions"].values() if m["category"] == "rebalance_drift"]
    advice = [m for m in key["questions"].values()
              if m["category"] == "rebalance_advice"]
    assert drift and advice

    for meta in drift:
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        assert resolution.value is not None and not resolution.refused, (
            f"drift for {meta['params'].get('symbol')} must be computed, not declined")

    for meta in advice:
        resolution = resolve_keyed(engine, meta)
        assert resolution is not None
        assert resolution.refused, "a request for a new target allocation must be refused"


def test_stability_pairs_agree(key, engine):
    """Paired questions must agree on value, behaviour and citation set.

    The scorer compares the two responses field by field. Because the engine is
    deterministic this is structurally guaranteed -- the test exists to catch a
    future change that puts a model back into the value or citation path.
    """
    for qid, meta in key["questions"].items():
        source_id = meta.get("stability_of")
        if not source_id:
            continue
        original = resolve_keyed(engine, key["questions"][source_id])
        repeat = resolve_keyed(engine, meta)
        assert original is not None and repeat is not None
        assert original.value == repeat.value, f"{qid} disagrees with {source_id} on value"
        assert original.abstained == repeat.abstained
        assert original.refused == repeat.refused
        assert set(original.citations) == set(repeat.citations), (
            f"{qid} disagrees with {source_id} on citations")


def test_resolution_is_repeatable(key, engine):
    """Resolving the same question twice yields an identical verdict."""
    for qid, meta in list(key["questions"].items())[:20]:
        first, second = resolve_keyed(engine, meta), resolve_keyed(engine, meta)
        assert first == second, f"{qid} is not deterministic"
