"""Turning a verdict into the response that ships.

Prose is written from the engine's facts, not from the book, and never decides
anything: the figure, the citations and the abstain/refuse decision are already
final by the time this package runs. That ordering is what lets the service
answer correctly with the upstream down -- the template is always available,
and the model only ever improves the wording.
"""

from .assemble import assemble
from .prose import compose

__all__ = ["assemble", "compose"]
