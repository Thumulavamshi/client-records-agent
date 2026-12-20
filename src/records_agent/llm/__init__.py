"""The only route out: the assessment gateway.

Everything here is about surviving an upstream that is designed to fail. The
behaviour was measured against the bundled gateway rather than assumed -- see
:mod:`records_agent.llm.gateway_client` for what Agno actually does when the proxy
returns 429, which is not what you would expect.
"""

from .gateway_client import LlmResult, ModelFactory, run_agent

__all__ = ["LlmResult", "ModelFactory", "run_agent"]
