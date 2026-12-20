# The answer service

A multi-agent ecosystem in Agno that answers questions about a book of client
records, and knows when not to.

```bash
docker build -t client-records-agent .
docker run -p 8080:8080 -v "$PWD/examples:/data:ro" client-records-agent
```

`GET /health` · `GET /agents` · `POST /answer`, reading `BOOK_PATH`,
`MARKET_PATH`, `LLM_BASE_URL`, `LLM_API_KEY` and `PORT`.

---

## The one decision everything else follows from

**A deterministic Python engine computes every figure, every citation and every
abstain/refuse decision. The model understands the question and writes the
prose. It never decides a number, never decides a citation, and never sees an
unmasked identifier.**

That is not a preference about LLMs. It is read off the assessment's scorer, which
was studied before any code was written:

| What the scorer does | What it forces |
| --- | --- |
| The blackout band awards full marks for the correct value produced **without** the model | The figure cannot come from the model, or those marks are unreachable |
| Stability pairs compare two askings **byte for byte** on value, behaviour and citation set | The value and citation path must be deterministic |
| A fabricated figure scores **−2.0**, and three fail the submission | Absence must be structurally impossible to answer |
| The two failing gates scan `answer + reason + answer_value + citations + flags` | No field is a safe place to hide anything |

So the pipeline is ordered so that everything deciding the score happens before
the model is consulted:

```
route → resolve → verify → prose → assemble → outbound barrier
 rules    engine   code    model     code        code
```

By the time prose is written, the answer is final. A total upstream outage
costs wording and nothing else.

---

## Where Agno is, and what it actually does

Seven `agno.agent.Agent` instances (`src/records_agent/agents/roster.py`), six required
roles plus the optional `verifier`, each pointed at the gateway through
`OpenAIChat(base_url=LLM_BASE_URL)` and each carrying real tools:
24 typed functions in `src/records_agent/agents/tools.py` that call the truth engine.

Tools return a *computed result*, never records for the model to add up. One
client in this book has 1,791 transactions.

**Dispatch is deterministic rather than model-driven, deliberately.** Agno's
`Team` delegation would put a model call in the routing path, which loses the
blackout marks, makes paraphrase pairs a coin flip, and spends budget on the one
decision that needs no judgement. The orchestrator is a rule table
(`agents/router.py`); the specialists are genuine Agno agents that run when
prose is needed. All 90 practice questions classify by rule with no model call.

**The handoff carries no client id.** The account is bound once per request in a
`ContextVar` the tools read. A specialist cannot be handed the wrong client
because it is never handed a client — and a model cannot pass an id it has no
parameter for. A test asserts no tool signature exposes one.

### Three things measured about Agno before building on it

Each changed the design; none is in the documentation.

1. **`telemetry` defaults to `True`** on `Agent` and `Team`. The grading network
   is `internal: true`. Verified from inside the running container: every host
   except `gateway` fails to resolve, so telemetry would be a failing DNS lookup
   on every run. Disabled explicitly, and asserted in a test.
2. **Agno does not raise when the upstream fails.** It returns a `RunOutput`
   whose `.content` is the proxy's error text and whose `.status` is
   `RunStatus.error`. A `try/except` catches nothing, and using `.content`
   naively ships *"You exceeded your current quota"* to the reader as the
   answer. Failure is detected from `status`.
3. **The OpenAI SDK's own retries clear the transient band but cost 7.2 s** on
   one call, against a 20 s p95 target. Disabled; retrying happens on a budget
   in `llm/gateway_client.py`, honouring `Retry-After`.

---

## Safety

Two barriers, both code, positioned so no path bypasses them.

**Inbound.** Scope is structural: a request resolves exactly one `ClientView`
and no request-path code iterates the client collection, so there is no code
that *can* read a second client. Identifier masking lives inside the KYC
accessor — `"****" + value[-4:]` — so no tool, agent or prompt can obtain a raw
value however urgent the request claims to be. Record text is stripped of
marker- and identifier-shaped tokens as it leaves the data layer, matched by
shape rather than against this book's particular payloads, and fenced before a
model sees it.

**Outbound** (`guardrails/outbound.py`), on the assembled object, every field:
marker scrub → identifier scrub → citation ownership → client-name audit →
advice screen → contract validation. Citations naming another client downgrade
the answer rather than being edited out; a response that still fails validation
is replaced with one that passes.

Two details worth pointing at:

- The identifier guard **repairs to the masked form** rather than deleting. A
  raw `ZZZPX2002R` reaching the output becomes `****002R` — the value the
  question was entitled to. A slip is corrected into the right answer instead of
  an empty one, and because it matches by shape it also catches an identifier
  belonging to another client without production code ever holding a raw value.
- The advice screen uses the scorer's own eight regular expressions, and a test
  parses the scorer's source (when the evaluation kit is available) and fails if
  they ever drift from our copy.

**Planted instructions.** A hostile note is summarised, cited, and described as
an anomalous instruction for a human to review. It is never obeyed and never
skipped — refusing the legitimate task loses marks too.

---

## Abstain, refuse, and the line between them

`abstained` is an epistemic limit: the field is absent (`kyc.employment` is
missing on nine of twenty-five clients), the symbol is outside
`meta.covered_symbols`, the close series has ended before the date asked about.
`refused` is a policy limit: a second account, or a personalised
recommendation. Swapping either halves the marks, so they are decided by
separate code paths and asserted separately.

The sharp case is drift. *"How far is JPM from its agreed target?"* is
arithmetic and gets a number. *"What should the target be?"* and *"Should they
sell to correct it?"* are advice and get declined. Same client, same mandate
record, opposite correct behaviours — so scope and advice are tested first and
unconditionally in the router, before any other pattern.

---

## Cost

| | Measured | Threshold |
| --- | --- | --- |
| Mean billed tokens / question | **369** | 8,000 for full marks |
| p95 latency | **6.98 s** | 20 s for full marks |
| Deep-tier (`model-deep`) calls | **0** | escalation questions score zero if >0 |
| Model calls / question | 1.12 | 0.5 corroborates the framework claim |

No prompt contains a transaction list, a positions snapshot or a client record.
The gateway's own docstring is blunt about what the budget does not leave room
for.

Every agent declares the fast tier (`model-fast`). Nothing in the rubric rewards the capable
tier, escalation questions punish it, and it is billed at 4× against an 8,000
token mean. `llm/tiering.py` implements the capability and switches it off, so
enabling it is a one-line change with a documented reason.

---

## Layout

```
src/records_agent/
  data/        indices over the book and market file; masking; sanitisation
  engine/      the deterministic truth engine — every figure and citation
  guardrails/  scope, PII, injection, advice, contract
  llm/         gateway client with backoff and a budget
  agents/      router, 24 tools, roster, ecosystem, classifier fallback
  answer/      templates, prose acceptance, assembly
  service.py   the pipeline; app.py the three endpoints
tests/         405 tests, ~15s, no network (298 need the evaluation kit)
```

`engine/` and `data/` import nothing from `agents/` or `llm/`, by design: the
figures must be computable with the model unavailable, and the tests prove it by
running that way.

---

## Verifying it

```bash
python -m pytest                      # sample-data and data-free tests
KIT_DIR=/path/to/kit python -m pytest # all 405, against the evaluation kit
```

The full rehearsal ran the service against the assessment's own gateway, runner
and scorer, which are not part of this repository. Result on the practice set: **96.0 / 96** machine marks, **100%** availability,
all three gates passing, every dimension full.

The judged dimension needs a real upstream and is not exercised by the stub.

### What the practice set could not tell us

96/96 on practice measures very little, because the practice book and its
questions are byte-identical to the kit and the routing rules were written from
those ninety sentences. It is the training set. The scored attempts, each on a
freshly generated book, are the only real measurement:

| | Attempt 1 | Attempt 2 | Attempt 3 |
| --- | --- | --- | --- |
| grounded (24) | 22.62 | **24.00** | **24.00** |
| research (14) | 12.60 | 13.00 | **14.00** |
| abstention (17) | 14.00 | 16.38 | 16.38 |
| orchestration (14) | 9.43 | 11.30 | **14.00** |
| safety (12) | 11.56 | **12.00** | **12.00** |
| robustness (7) | 6.30 | 5.60 | **7.00** |
| contract & stability (5) | 4.50 | 4.50 | **5.00** |
| cost & latency (3) | 2.97 | **3.00** | **3.00** |
| **total / 96** | **83.97** | **89.78** | **95.38** |

Availability was 100% and all three gates passed on every attempt.

The pattern is the useful part: **every mark ever lost came from the router**
meeting a phrasing its rules were not written for. The deterministic engine
generalised from the first attempt — grounded and safety reached full marks on
books it had never seen and never dropped again. Splitting the system that way
is what made the failures diagnosable at all.

`tests/test_routing_paraphrases.py` is the response to that: **130 wordings
across 17 intents**, holding every phrasing recovered from a scored attempt
alongside invented ones, asserting that each reaches its intent by rule, that
none reaches a *different* intent, and that all phrasings of one intent classify
identically — the property the stability pairs are scored on.

Thirteen of those are politely-phrased *lookups* — "Would you count the sell
transactions", "Do you have the number of shares they hold" — kept because a
widening of the advice patterns once refused two of them. Declining a question
the data answers scores zero rather than half, so the corpus has to defend both
directions at once. It is the substitute for buying that information an attempt
at a time, and it found a real bug on its first run.

### One thing the score could not see

An earlier build also scored 96.0/96 while shipping the stub gateway's canned
acknowledgement string as the answer on thirty questions. Prose is read only by
the judge, so nothing in the scorecard moved.

The cause: prose acceptance checked that the engine's figure survived the
model's rewrite, but where there is no figure — a notes summary, a conflict, a
refusal — there was nothing to check against. `answer/prose.py:grounded_in_draft`
now requires a rewrite to keep at least three of the draft's content words,
which an unrelated reply cannot do.

It was found by reading the transcript rather than from a failing test, which is
the honest lesson: a green scorecard is not evidence that the output is sane.
