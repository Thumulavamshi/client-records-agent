"""The deterministic truth engine.

Every figure, every citation and every abstain/refuse decision in a response
originates here, in Python, with no model involved. Three properties of the
grading depend on that and cannot be recovered any other way:

  * the blackout band awards full marks for the correct value produced *without*
    the model;
  * the stability pairs compare two askings byte for byte on value, behaviour
    and citation set;
  * inventing a figure scores negative marks and, repeated, fails the
    submission outright.

Nothing in this package imports the agent or LLM layers.
"""
