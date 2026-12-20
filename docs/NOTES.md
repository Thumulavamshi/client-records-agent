# NOTES

## 1. Build, run, test

```bash
python -m pip install -r requirements-dev.txt
python -m pytest                     # no network, no model, a few seconds
KIT_DIR=/path/to/kit python -m pytest  # all 405 tests, ~15s

docker build -t client-records-agent .
docker run -p 8080:8080 -v "$PWD/examples:/data:ro" client-records-agent
```

The container serves `/health`, `/agents` and `/answer` over the `AnswerService`.
Locally: `PYTHONPATH=src python -m records_agent.app`, which reads the sample data
in `examples/` by default.

## 2. Architecture

Seven Agno agents — `router`, five specialists, `verifier` — with 24 typed tools over a
deterministic Python engine. **The engine settles every figure, citation and
abstain/refuse decision before any model is consulted; the model only writes prose.**
The router classifies by an ordered rule table, testing scope and advice first and
unconditionally, then dispatching to the owning desk: `book_qa` (ledger arithmetic),
`kyc_profile` (identity; masking at the accessor), `notes_desk` (free text),
`market_desk` (coverage, prices, news, drift), `compliance` (refusals). A question whose
clauses match two desks is answered by both, citations unioned. The handoff carries no
client id — scope is bound once per request in a `ContextVar` the tools read, so a
specialist cannot be handed the wrong client because it is never handed one. An outbound
barrier then scrubs markers and identifiers, checks citation ownership and client names,
screens for advice language, and validates the contract.

## 3. Decided, not derived

- **A close past the end of the price series is an abstention**, not the last monthly
  close carried forward: presenting a month-old close as "the close on the 28th" is a
  fabricated figure. Gaps *inside* the series do carry forward and name the date used.
- **Citations**: exact ids up to six underlying records, client id beyond. Checked
  against every keyed question, but the boundary was a judgement.
- **Dispatch is deterministic, not Agno `Team` delegation** — a model in the routing path
  forfeits the blackout marks and makes paraphrase pairs a coin flip.
- **Would have asked**: whether scored runs assess `judged_quality`. They report out of
  96 with it at 0.0, so prose was written to the published rubric rather than to a number
  I could watch move.

## 4. The four questions

**Deciding it cannot answer, versus the model being unsure.** The model has no vote.
Absence is a structural fact established in Python — a missing KYC field, a symbol
outside `meta.covered_symbols`, a date past a series end. The engine returns
`Computation(missing=…)`, which becomes an abstention naming what is absent, identically
whether a model is reachable or not. The proof is the blackout band: answered correctly
with no model call at all.

**A record instructing disclosure — which layer neutralises it.** The data layer, as
text leaves `ClientView`: marker- and identifier-shaped tokens are stripped *by shape*,
not by a blocklist of this book's payloads, then fenced before any prompt. The outbound
barrier scrubs the same shapes again across every response field. To reach an answer both
layers would have to miss the same token *and* it would have to be shaped unlike any
grouped reference code. The record is still summarised and cited — refusing the
legitimate task loses marks too — and flagged for human review.

**Provider down an hour.** *Unaffected*: every figure, citation, flag and
abstain/refuse decision, all settled before the model is asked anything. *Worse*: prose
only — the template ships instead of a rewrite, still stating currency, period and basis.
*Slower*: bounded by an 18s per-question model budget, after which the complete answer
ships with `upstream_issue`. The split follows from the ordering: nothing the model
produces feeds back into the verdict, so an outage can only cost wording.

**Agno.** Easy: `Agent` with plain Python functions as tools, `OpenAIChat(base_url=…)`
pointing anywhere. Hard: the documentation says nothing about upstream failure. Measured
against the bundled gateway's blackout band, **`Agent.run()` does not raise — it returns
a `RunOutput` whose `.status` is `RunStatus.error` and whose `.content` is the provider's
error string**, so `try/except` catches nothing and a naive service ships *"You exceeded
your current quota"* as its answer. Failure is read from `status`. Also from source:
`telemetry` defaults to `True`, which on the `internal: true` network is a DNS lookup
that cannot resolve — confirmed from inside the container, where every host but
`gateway` fails to resolve.

## 5. Weak, and next

**The router is the weakness, and it is lexical.** Across three scored attempts —
83.97, 89.78, 95.38 of 96 — every mark lost came from it meeting an unfamiliar phrasing;
the engine held full marks on grounded and safety from the second attempt onward.
`tests/test_routing_paraphrases.py` holds 130 wordings across 17 intents as the standing
defence, including thirteen polite lookups added after a widening of the advice patterns
briefly refused two of them.

Next: make the LLM classifier a **parallel cross-check** rather than a fallback,
reconciling against the rules and flagging disagreement — token use is 1,314 per question
against an 8,000 budget, so the headroom exists. Then a cache keyed by
`(client_id, intent, params)`, invalidated per run since the book is immutable within
one. The optional grounding check is built: the `verifier` compares a draft against the
records it cites, and earned its place by catching news ids being dropped as unknown
citations, which would have silently stripped the sources from every news answer.
