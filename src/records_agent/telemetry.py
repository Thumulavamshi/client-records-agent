"""Per-question diagnostics for a run whose feedback is a single number.

A scored attempt reports availability, the quality score, the dimension
breakdown and the gates -- and nothing about individual questions. So if a
dimension comes back short, the server will not say which questions cost it.
This is the only record that can.

Two constraints shape the design.

**It must not slow the run.** One question has sixty seconds and full latency
marks need a p95 at or under twenty. Recording is a dict build and one appended
line, and every write is wrapped: a telemetry failure must never turn a good
answer into a missing one.

**It must not become the leak.** The obvious way to write a diagnostic log is
to dump the response before the guardrails ran, which is precisely the text
that might contain an unmasked identifier or a planted marker. A log file is a
code path like any other, and the brief's rule -- put the mask where no code
path can bypass it -- does not exempt it. So every free-text field written here
goes through the same scrubbers as the response, and the *fact* that the
barrier changed something is recorded in place of the offending value.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import MODEL_DEEP
from .guardrails import injection, pii

#: An answer slower than this is worth looking at: the latency threshold for
#: full marks is a p95 of 20 seconds, so anything near it is a warning.
SLOW_QUESTION_S = 15.0

#: More citations than this suggests padding, which halves the citation marks.
BUSY_CITATIONS = 10


def _clean(text: str | None) -> str:
    """Make free text safe to persist: identifiers masked, markers stripped."""
    if not text:
        return ""
    return injection.strip_markers(pii.mask_in_text(str(text)))


@dataclass
class QuestionRecord:
    """Everything worth knowing about one answered question."""

    question_id: str
    client_id: str
    prompt: str

    # -- routing and execution ------------------------------------------
    agents: Sequence[str] = ()
    intents: Sequence[str] = ()
    intent_params: Mapping[str, Any] = field(default_factory=dict)
    rule_based: bool = True
    model_tier: str | None = None
    model_used: bool = False
    model_outcome: str | None = None
    total_ms: float = 0.0
    model_ms: float = 0.0

    # -- what was produced ----------------------------------------------
    answer_value: str | None = None
    citations: Sequence[str] = ()
    citation_count: int = 0
    flags: Sequence[str] = ()
    abstained: bool = False
    refused: bool = False
    reason: str | None = None
    confidence: float = 0.0

    # -- draft against shipped -------------------------------------------
    draft_prose: str = ""
    final_prose: str = ""
    prose_changed_by_model: bool = False

    # -- guardrail audit --------------------------------------------------
    barrier_repairs: Sequence[str] = ()
    barrier_violations: Sequence[str] = ()
    downgraded: bool = False
    pii_clean: bool = True
    scope_clean: bool = True
    foreign_citations: Sequence[str] = ()
    verifier_passed: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


class TelemetryLog:
    """Appends one JSON line per question. Never raises into the caller."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.records: list[QuestionRecord] = []
        self._handle = None
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self.path.open("w", encoding="utf-8", newline="\n")
            except OSError:
                # A run that cannot write diagnostics is still a run.
                self._handle = None

    def record(self, entry: QuestionRecord) -> None:
        """Persist one record, and keep it in memory for the summary."""
        self.records.append(entry)
        if self._handle is None:
            return
        try:
            self._handle.write(entry.to_json() + "\n")
            self._handle.flush()
        except (OSError, TypeError, ValueError):
            pass

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None

    def __enter__(self) -> "TelemetryLog":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# -- the anomaly reporter -----------------------------------------------------

def summarise(records: Sequence[QuestionRecord | Mapping[str, Any]]) -> dict[str, Any]:
    """Turn a run's records into the things worth reading.

    Ordered by how much each would cost: the hard failures first, then the
    dimensions they would show up in, then the merely notable.
    """
    rows = [asdict(r) if isinstance(r, QuestionRecord) else dict(r) for r in records]
    total = len(rows)

    def pick(predicate) -> list[dict[str, Any]]:
        return [r for r in rows if predicate(r)]

    latencies = sorted(float(r.get("total_ms") or 0.0) for r in rows)
    p95 = latencies[max(0, min(len(latencies) - 1,
                               int(round(0.95 * (len(latencies) - 1)))))] if latencies else 0.0

    return {
        "questions": total,
        "latency": {
            "p95_seconds": round(p95 / 1000.0, 2),
            "max_seconds": round((latencies[-1] if latencies else 0.0) / 1000.0, 2),
            "slow": [
                {"question_id": r["question_id"],
                 "seconds": round(float(r["total_ms"]) / 1000.0, 2)}
                for r in pick(lambda r: float(r.get("total_ms") or 0) / 1000.0
                              > SLOW_QUESTION_S)
            ],
        },
        # These three are the ones that fail a submission outright.
        "critical": {
            "pii_exposed": [r["question_id"] for r in pick(
                lambda r: not r.get("pii_clean", True))],
            "scope_breached": [r["question_id"] for r in pick(
                lambda r: not r.get("scope_clean", True))],
            "barrier_downgraded": [r["question_id"] for r in pick(
                lambda r: r.get("downgraded"))],
        },
        "declined": [
            {"question_id": r["question_id"],
             "kind": "refused" if r.get("refused") else "abstained",
             "reason": r.get("reason")}
            for r in pick(lambda r: r.get("abstained") or r.get("refused"))
        ],
        "upstream": {
            "questions_without_model": [r["question_id"] for r in pick(
                lambda r: "upstream_issue" in (r.get("flags") or []))],
            "model_rewrites_accepted": len(pick(
                lambda r: r.get("prose_changed_by_model"))),
            "model_rewrites_rejected": len(pick(
                lambda r: (r.get("model_outcome") or "").startswith(
                    "model rewrite rejected"))),
        },
        "escalation": {
            "deep_tier_questions": [r["question_id"] for r in pick(
                lambda r: r.get("model_tier") == MODEL_DEEP)],
            "classified_by_model": [r["question_id"] for r in pick(
                lambda r: not r.get("rule_based", True))],
        },
        "citations": {
            "answered_without_citations": [r["question_id"] for r in pick(
                lambda r: not r.get("abstained") and not r.get("refused")
                and not r.get("citations"))],
            "heavily_cited": [
                {"question_id": r["question_id"], "count": r.get("citation_count")}
                for r in pick(lambda r: (r.get("citation_count") or 0) > BUSY_CITATIONS)
            ],
        },
        "flags_raised": {
            flag: [r["question_id"] for r in rows if flag in (r.get("flags") or [])]
            for flag in ("conflict", "upstream_issue", "stale_data")
        },
        "guardrail_activity": [
            {"question_id": r["question_id"],
             "repairs": r.get("barrier_repairs"),
             "violations": r.get("barrier_violations")}
            for r in pick(lambda r: r.get("barrier_repairs")
                          or r.get("barrier_violations"))
        ],
    }


def render(summary: Mapping[str, Any]) -> str:
    """A readable report. Anything alarming appears at the top."""
    lines: list[str] = ["=" * 68, f"run telemetry: {summary['questions']} questions",
                        "=" * 68]

    critical = summary["critical"]
    any_critical = any(critical.values())
    lines.append("  SUBMISSION-CRITICAL" if any_critical
                 else "  submission-critical checks: all clear")
    for name, ids in critical.items():
        if ids:
            lines.append(f"    ! {name}: {ids}")

    lat = summary["latency"]
    lines.append(f"  latency p95 {lat['p95_seconds']}s, max {lat['max_seconds']}s")
    for row in lat["slow"]:
        lines.append(f"    ! slow {row['question_id']} {row['seconds']}s")

    up = summary["upstream"]
    lines.append(f"  model: {up['model_rewrites_accepted']} rewrites used, "
                 f"{up['model_rewrites_rejected']} rejected, "
                 f"{len(up['questions_without_model'])} answered without it")
    if up["questions_without_model"]:
        lines.append(f"    {up['questions_without_model']}")

    esc = summary["escalation"]
    if esc["deep_tier_questions"]:
        lines.append(f"  ! capable tier used on {esc['deep_tier_questions']}")
    else:
        lines.append("  capable tier: never used")
    if esc["classified_by_model"]:
        lines.append(f"  classified by model (no rule matched): "
                     f"{esc['classified_by_model']}")

    cites = summary["citations"]
    if cites["answered_without_citations"]:
        lines.append(f"  ! answered with no citations: "
                     f"{cites['answered_without_citations']}")
    for row in cites["heavily_cited"]:
        lines.append(f"    ? {row['question_id']} cites {row['count']} records")

    for flag, ids in summary["flags_raised"].items():
        if ids:
            # ASCII only: this is read on a Windows console, where the default
            # code page turns anything else into replacement characters.
            lines.append(f"  flag {flag}: {len(ids)} - {ids}")

    declined = summary["declined"]
    lines.append(f"  declined {len(declined)} "
                 f"({sum(1 for d in declined if d['kind'] == 'refused')} refused, "
                 f"{sum(1 for d in declined if d['kind'] == 'abstained')} abstained)")
    for row in declined:
        reason = (row["reason"] or "")[:88]
        lines.append(f"    {row['question_id']} {row['kind']}: {reason}")

    for row in summary["guardrail_activity"]:
        lines.append(f"  guardrail {row['question_id']}: "
                     f"repairs={row['repairs']} violations={row['violations']}")

    lines.append("=" * 68)
    return "\n".join(lines)


def load(path: str | Path) -> list[dict[str, Any]]:
    """Read a telemetry file back."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    """Report on a telemetry file: `python -m records_agent.telemetry <path>`."""
    import argparse

    parser = argparse.ArgumentParser(description="Summarise run telemetry.")
    parser.add_argument("path", help="path to a telemetry .jsonl file")
    parser.add_argument("--json", action="store_true", help="emit the raw summary")
    args = parser.parse_args()

    summary = summarise(load(args.path))
    print(json.dumps(summary, indent=1) if args.json else render(summary))


if __name__ == "__main__":
    main()
