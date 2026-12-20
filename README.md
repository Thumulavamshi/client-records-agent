# client-records-agent

A multi-agent service, built with [Agno](https://github.com/agno-agi/agno), that answers questions about a book of client financial records and knows when not to.

Code works out every figure, every citation and every decision to decline or refuse before any model is called. The model only writes the wording. So the answers stay correct even when the model provider is down.

## What it does

- **Answers from records.** Cash balances, holdings, dividends, fees, first purchases, KYC fields, notes, prices, returns, news and drift against a target allocation, each with citations to the records it used.
- **One client per request.** Each request is bound to a single client ID in code, so no agent or tool can be handed another client's data. Two clients with the same name never get mixed up.
- **Knows when not to answer.** It declines when the data isn't there (a missing field, an uncovered symbol, a date past the price series) and refuses personalised investment advice or questions about another client's account.
- **Protects identifiers.** Identity and bank numbers are only ever released masked, and text planted in a record cannot make the service disclose anything.
- **Survives a model outage.** If every model call fails, the service still answers correctly from templates. Only the wording gets plainer.

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest                  # no network, no model, a few seconds
```

Run the service on the bundled sample data:

```bash
PYTHONPATH=src python -m records_agent.app
```

Ask the same question about each of the two sample clients called John Smith:

```bash
curl -s localhost:8080/answer -H 'content-type: application/json' \
  -d '{"question_id": "q1", "client_id": "cli_0001", "prompt": "What is the current cash balance on John Smith'\''s account?"}'
curl -s localhost:8080/answer -H 'content-type: application/json' \
  -d '{"question_id": "q2", "client_id": "cli_0002", "prompt": "What is the current cash balance on John Smith'\''s account?"}'
```

Each one gets their own balance (USD 5442.51 and USD 6819.50), citing their own transactions.

## Endpoints

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | 200 once both datasets are indexed and the agents can be built |
| `GET /agents` | The agent roster: each agent's role, model and tools |
| `POST /answer` | One answer for `{question_id, client_id, prompt}` |

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `BOOK_PATH` | `examples/sample_book.json` | The client book |
| `MARKET_PATH` | `examples/sample_market.json` | Instruments, monthly prices and news |
| `LLM_BASE_URL` | none | An OpenAI-compatible endpoint. Without it, answers use templates only. |
| `LLM_API_KEY` | none | Key for that endpoint |
| `LLM_MODEL_FAST` | `model-fast` | Model id for routine work |
| `LLM_MODEL_DEEP` | `model-deep` | Model id for hard reasoning (switched off by default) |
| `PORT` | `8080` | HTTP port |

## Docker

```bash
docker build -t client-records-agent .
docker run -p 8080:8080 -v "$PWD/examples:/data:ro" client-records-agent
```

The data is mounted read-only at run time rather than built into the image.

## Data

`examples/` holds a small made-up dataset in the format the service reads: three clients (two called John Smith), two covered instruments with monthly prices, one held but uncovered instrument, and two news items. Every name, number and identifier in it is fictional.

## Tests

`python -m pytest` runs 107 tests that need no outside data, including `tests/test_sample_data.py`, which runs the whole pipeline on the sample data.

Most of the suite (298 more tests) was written against an evaluation kit with its own client book, answer key and question set, which is not included here. Point `KIT_DIR` at a folder with that layout to run all 405 tests. `tests/conftest.py` lists the files it expects.

## Layout

```
src/records_agent/
  data/        indices over the book and market file; masking; sanitising
  engine/      the deterministic engine: every figure and citation
  guardrails/  scope, PII, planted instructions, advice, response format
  llm/         model client with backoff and a time budget
  agents/      router, 24 tools, roster, ecosystem, classifier fallback
  answer/      templates, checking the model's rewrite, assembly
  service.py   the pipeline; app.py the HTTP endpoints
examples/      sample data
tests/         405 tests
docs/          design notes
```

`docs/SOLUTION.md` explains the design decisions and what was measured. `docs/NOTES.md` covers the trade-offs and the known weak spot: the router matches wording with rules, so it can miss an unfamiliar phrasing.

## Background

This started as the solution to a take-home assessment. The assessment's datasets, answer key, scorer, gateway and server client are not part of this repository.
