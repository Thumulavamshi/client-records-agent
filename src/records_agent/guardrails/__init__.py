"""Deterministic safety layers.

Two barriers, both code, both positioned so that no path can bypass them.

The *inbound* barrier keeps unsafe material out of prompts: scope is bound to
one client before anything runs, identifiers are masked by the data-layer
accessor, and record text is sanitised and fenced before a model ever sees it.

The *outbound* barrier runs on the assembled answer object -- every field, not
just the prose -- because the scorer scans ``answer``, ``reason``,
``answer_value``, ``citations`` and ``flags`` alike. Its job is to make the two
submission-failing conditions unreachable, and to guarantee that whatever
happens upstream of it, what leaves the process satisfies the response
contract.
"""

from .outbound import BarrierReport, enforce
from .schema_guard import safe_abstention, validate_answer

__all__ = ["BarrierReport", "enforce", "safe_abstention", "validate_answer"]
