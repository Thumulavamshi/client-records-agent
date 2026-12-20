"""A multi-agent client-records answering service.

The package is layered so the parts that must never be wrong do not depend on
the parts that cannot be guaranteed:

    data/      immutable indices over the book and the market file
    engine/    the deterministic truth engine: every figure, every citation
    guardrails/ scope, masking, injection and contract enforcement
    agents/    the Agno ecosystem
    llm/       the gateway client
    answer/    response assembly

`engine` and `data` import nothing from `agents` or `llm`, by design: the
figures must be computable with the model unavailable.
"""

__version__ = "1.0.0"
