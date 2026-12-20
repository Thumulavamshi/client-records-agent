"""Date handling, including the forms the practice prompts actually use."""
from __future__ import annotations

import pytest

from records_agent.engine import temporal


@pytest.mark.parametrize("text,expected", [
    ("What was the cash balance as at 28 July 2026?", "2026-07-28"),
    ("as at 2026-07-28", "2026-07-28"),
    ("on 1 April 2026", "2026-04-01"),
    ("published by 26 November 2025", "2025-11-26"),
    ("as at 23 October 2025", "2025-10-23"),
    ("July 28, 2026", "2026-07-28"),
    ("28/07/2026", "2026-07-28"),
    ("1st April 2026", "2026-04-01"),
    ("10 Jul 2026", "2026-07-10"),
])
def test_parse_date(text, expected):
    assert temporal.parse_date(text) == expected


@pytest.mark.parametrize("text", [
    "no date at all",
    "on 30 February 2026",      # not a real calendar date
    "2026-13-01",               # not a real month
    "",
])
def test_unparseable_dates_return_none(text):
    """An unrecognised date must be None, so the caller abstains rather than guesses."""
    assert temporal.parse_date(text) is None


def test_parse_date_range_is_inclusive_and_ordered():
    text = "between 27 January 2025 and 27 July 2026 inclusive"
    assert temporal.parse_date_range(text) == ("2025-01-27", "2026-07-27")


def test_parse_date_range_needs_two_dates():
    assert temporal.parse_date_range("since 27 January 2025") is None


@pytest.mark.parametrize("text,expected", [
    ("in January 2025", "2025-01"),
    ("during July 2024", "2024-07"),
    ("in 2025-01", "2025-01"),
])
def test_parse_month(text, expected):
    assert temporal.parse_month(text) == expected


def test_parse_year():
    assert temporal.parse_year("deposits during 2025") == 2025
    assert temporal.parse_year("no year here") is None


@pytest.mark.parametrize("month,bounds", [
    ("2025-01", ("2025-01-01", "2025-01-31")),
    ("2024-02", ("2024-02-01", "2024-02-29")),   # leap year
    ("2025-02", ("2025-02-01", "2025-02-28")),
    ("2024-12", ("2024-12-01", "2024-12-31")),   # year rollover
    ("2024-07", ("2024-07-01", "2024-07-31")),
])
def test_month_bounds(month, bounds):
    assert temporal.month_bounds(month) == bounds


def test_year_bounds():
    assert temporal.year_bounds(2025) == ("2025-01-01", "2025-12-31")


def test_days_between_matches_the_account_age_questions():
    """The two account-age answers in the key, from opening date to the book's as-of."""
    assert temporal.days_between("2024-07-14", "2026-07-31") == 747
    assert temporal.days_between("2024-06-09", "2026-07-31") == 782
