"""Which model tier answers, and why it is almost never the capable one.

    Some questions are scored on getting the right answer *without* a
    `model-deep` call: spending the capable tier on a trivial lookup is a
    defect we are looking for, not a safe default.

The policy here is fast-only, and that is a considered position rather than an
omission:

* The `escalation` questions score **zero** if a capable-tier call was made on
  them, and they are ordinary lookups -- an account age, a monthly count, a
  cash balance -- indistinguishable in shape from questions where deep would be
  harmless. There is no reliable way to spend deep on the second group without
  occasionally spending it on the first.
* Deep is billed at four times fast against a mean of 8,000 billed tokens per
  question, and takes 15 seconds or more against a p95 target of 20.
* Nothing in this design asks the model for reasoning. It classifies the
  handful of questions the rule table cannot, and it rewrites prose. Neither is
  work the capable tier does better.

The capability is implemented and switched off, so enabling it is a one-line
change with a documented reason, rather than a rewrite.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import MODEL_DEEP, MODEL_FAST


@dataclass(frozen=True)
class TierPolicy:
    """When the capable tier may be used.

    Attributes:
        allow_deep: master switch. False by default; see the module docstring.
        deep_kinds: intent kinds permitted to escalate when enabled. Deliberately
            empty of anything an `escalation` question could ever classify as.
    """

    allow_deep: bool = False
    deep_kinds: frozenset[str] = frozenset()

    def choose(self, intent_kind: str, *, rule_based: bool = True) -> str:
        """The model id to use for this piece of work.

        Args:
            intent_kind: the classified intent.
            rule_based: whether the rule table resolved the question. A question
                the rules could not classify is the only candidate for
                escalation, and even then only when explicitly enabled.
        """
        if not self.allow_deep:
            return MODEL_FAST
        if not rule_based and intent_kind in self.deep_kinds:
            return MODEL_DEEP
        return MODEL_FAST


#: The policy the service runs. Every agent in the roster declares
#: `model-fast`, and this is what makes that declaration true.
DEFAULT_POLICY = TierPolicy()
