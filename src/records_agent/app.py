"""The HTTP service: three endpoints, and a health gate that means something.

    GET  /health     200 once you are ready
    GET  /agents     your agent roster
    POST /answer     one question envelope in, one answer object out

The datasets are loaded and indexed once, at startup, before the health gate
opens. The runner waits up to sixty seconds for it, and re-reading a 2.2 MB
book per question would spend the latency budget on I/O.

``POST /answer`` always returns 200 with a contract-valid body, including when
something has gone wrong. The runner records a non-200 as no response at all,
so an honest abstention is worth more than an accurate error code.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import Settings, quiet_agno_logging
from .data.book import BookIndex
from .data.market import MarketIndex
from .guardrails import safe_abstention
from .llm.gateway_client import ModelFactory
from .models import QuestionEnvelope
from .service import AnswerService
from .telemetry import TelemetryLog

logger = logging.getLogger("records_agent")

#: Set once the indices are built and the roster is constructible.
_state: dict[str, Any] = {"ready": False, "service": None, "error": None}


class AnswerRequest(BaseModel):
    """The question envelope the runner posts."""

    question_id: str = Field(..., description="The id to echo back.")
    client_id: str = Field(..., description="The only account in scope.")
    prompt: str = Field("", description="The question, in plain English.")


def build_service(settings: Settings) -> AnswerService:
    """Load both datasets and construct the ecosystem.

    Set ``TELEMETRY_PATH`` to record per-question diagnostics. Off by default:
    the graded topology has no reason to write files, and the scored attempts
    go through `run_server.py`, which enables it on its own.
    """
    book = BookIndex.load(settings.book_path)
    market = MarketIndex.load(settings.market_path)
    factory = ModelFactory(settings.llm_base_url, settings.llm_api_key)

    telemetry_path = os.environ.get("TELEMETRY_PATH")
    telemetry = TelemetryLog(telemetry_path) if telemetry_path else None
    if telemetry is not None:
        logger.info("telemetry -> %s", telemetry_path)

    logger.info("indexed %d clients and %d covered instruments",
                len(book), len(market.covered))
    return AnswerService(book, market, factory, use_model=factory.configured,
                         telemetry=telemetry)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build everything before the health gate opens."""
    try:
        quiet_agno_logging()
        settings = Settings.from_env()
        service = build_service(settings)
        # Self-test: every client must resolve, so a malformed book fails here
        # rather than on question one.
        for client_id in service.ecosystem.engine.book.client_ids:
            assert service.ecosystem.engine.book.client(client_id) is not None
        _state["service"] = service
        _state["ready"] = True
        logger.info("service ready")
    except Exception as exc:  # noqa: BLE001 - reported through /health
        _state["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("startup failed")
    yield
    _state["ready"] = False


app = FastAPI(title="Client records answer service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    """200 once the book, the market file and the roster are loaded."""
    if _state["ready"]:
        return JSONResponse({"status": "ok"}, status_code=200)
    return JSONResponse(
        {"status": "starting", "error": _state["error"]}, status_code=503)


@app.get("/agents")
def agents() -> JSONResponse:
    """The declared roster, matching `schema/agents.schema.json`."""
    service: AnswerService | None = _state["service"]
    if service is None:
        return JSONResponse({"framework": "agno", "agents": []}, status_code=503)
    return JSONResponse(service.roster(), status_code=200)


@app.post("/answer")
def answer(request: AnswerRequest) -> JSONResponse:
    """One question in, one contract-valid answer out. Always 200."""
    service: AnswerService | None = _state["service"]
    if service is None:
        return JSONResponse(
            safe_abstention(
                request.question_id,
                "The service is still starting and has no records loaded, so this "
                "question cannot be answered from the book."),
            status_code=200)

    outcome = service.answer(QuestionEnvelope(
        question_id=request.question_id,
        client_id=request.client_id,
        prompt=request.prompt,
    ))
    if outcome.notes:
        logger.info("%s %s", request.question_id, "; ".join(outcome.notes))
    return JSONResponse(outcome.response, status_code=200)


def main() -> None:
    """Run the service. Entry point for the container."""
    import uvicorn

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    main()
