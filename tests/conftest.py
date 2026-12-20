"""Shared fixtures: the datasets and the answer-key artefacts, loaded once.

Most tests here were written against an evaluation kit (a client book, a market
file, an answer key, a leak map and a question set) that is not part of this
repository. To run them, point KIT_DIR at a folder with this layout:

    KIT_DIR/data/client_book.json
    KIT_DIR/data/market_data.json
    KIT_DIR/harness/practice_key.json
    KIT_DIR/harness/practice_leakmap.json
    KIT_DIR/harness/score.py
    KIT_DIR/questions/practice_questions.jsonl
    KIT_DIR/schema/agents.schema.json

Without it, every test that needs one of those files is skipped. The tests that
need no data, and the sample-data tests in ``test_sample_data.py``, always run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from records_agent.data.book import BookIndex
from records_agent.data.market import MarketIndex
from records_agent.engine.resolve import Engine

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = Path(os.environ.get("KIT_DIR") or REPO_ROOT)


def kit_path(*parts: str) -> Path:
    """A file from the evaluation kit, or a skip if the kit is not available."""
    path = KIT_DIR.joinpath(*parts)
    if not path.is_file():
        pytest.skip(f"{'/'.join(parts)} not found; set KIT_DIR to run this test")
    return path


@pytest.fixture(scope="session")
def book() -> BookIndex:
    return BookIndex.load(kit_path("data", "client_book.json"))


@pytest.fixture(scope="session")
def market() -> MarketIndex:
    return MarketIndex.load(kit_path("data", "market_data.json"))


@pytest.fixture(scope="session")
def engine(book: BookIndex, market: MarketIndex) -> Engine:
    return Engine(book, market)


@pytest.fixture(scope="session")
def key() -> dict:
    return json.loads(kit_path("harness", "practice_key.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def leakmap() -> dict:
    return json.loads(kit_path("harness", "practice_leakmap.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def questions() -> dict[str, dict]:
    rows = [
        json.loads(line)
        for line in kit_path("questions", "practice_questions.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {row["question_id"]: row for row in rows}
