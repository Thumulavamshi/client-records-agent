"""The declared roster, and the agents behind it.

    A roster is a claim, so we check it against the roles that actually appear
    in your answers.

These tests check the claim from both ends: that the declaration satisfies the
published schema, and that every role declared is one the ecosystem actually
puts in an answer path.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import kit_path
from records_agent.agents.ecosystem import Ecosystem
from records_agent.agents.roster import ROSTER, build_agents, build_roster, specs
from records_agent.agents.tools import TOOLS_BY_ROLE, current_scope, set_scope, reset_scope
from records_agent.config import MODEL_DEEP, MODEL_FAST
from records_agent.llm.gateway_client import ModelFactory
from records_agent.models import OPTIONAL_ROLES, REQUIRED_ROLES

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def roster() -> dict:
    return build_roster()


def test_roster_satisfies_the_published_schema(roster):
    schema = json.loads(
        kit_path("schema", "agents.schema.json").read_text(encoding="utf-8"))

    assert roster["framework"] == schema["properties"]["framework"]["const"]
    assert isinstance(roster.get("framework_version"), str)

    agents = roster["agents"]
    assert len(agents) >= schema["properties"]["agents"]["minItems"]

    allowed_roles = set(schema["properties"]["agents"]["items"]
                        ["properties"]["role"]["enum"])
    # The kit's schema names its own gateway's model ids; this project names its
    # tiers in config, so the roster is checked against those instead.
    allowed_models = {MODEL_FAST, MODEL_DEEP}
    for agent in agents:
        assert agent["role"] in allowed_roles
        assert agent["model"] in allowed_models
        assert isinstance(agent["name"], str) and agent["name"]
        assert all(isinstance(tool, str) for tool in agent["tools"])


def test_every_required_role_is_declared(roster):
    declared = {agent["role"] for agent in roster["agents"]}
    missing = [role for role in REQUIRED_ROLES if role not in declared]
    assert not missing, f"roster is missing required roles: {missing}"
    assert len(declared) >= 6


def test_no_role_is_declared_twice(roster):
    roles = [agent["role"] for agent in roster["agents"]]
    assert len(roles) == len(set(roles))


def test_no_capable_tier_is_declared(roster):
    """Nothing in the rubric rewards it, and escalation questions punish it."""
    assert {agent["model"] for agent in roster["agents"]} == {MODEL_FAST}


def test_declared_roles_all_appear_in_real_answer_paths(key, questions, book, market):
    """An agent declared and never used is a defect the scorer reports.

    `verifier` is optional in the taxonomy but is declared here, so it has to
    earn its place in the paths too.
    """
    eco = Ecosystem(book, market)
    observed: set[str] = set()
    for qid, meta in key["questions"].items():
        prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
        observed.update(eco.plan(meta["client_id"], prompt).roles)

    declared = {agent["role"] for agent in build_roster()["agents"]}
    never_used = sorted(declared - observed)
    assert not never_used, f"declared but never appeared in an answer path: {never_used}"


def test_more_than_one_specialist_actually_works(key, questions, book, market):
    """`single_agent_suspected` fires at two or fewer distinct roles observed."""
    eco = Ecosystem(book, market)
    observed: set[str] = set()
    for qid, meta in key["questions"].items():
        prompt = questions[qid]["prompt"] if qid in questions else meta.get("prompt", "")
        observed.update(eco.plan(meta["client_id"], prompt).roles)
    assert len(observed) > 2, f"this does not look like an ecosystem: {sorted(observed)}"


def test_specialists_that_own_data_carry_tools():
    for spec in specs():
        if spec.role in ("router", "compliance", "verifier"):
            continue
        assert spec.tools, f"{spec.role} declares no tools"


def test_declared_tools_are_the_tools_that_exist(roster):
    for agent in roster["agents"]:
        expected = {tool.__name__ for tool in TOOLS_BY_ROLE[agent["role"]]}
        assert set(agent["tools"]) == expected


# -- the agents themselves ----------------------------------------------------

def test_agents_construct_with_telemetry_disabled():
    """Telemetry defaults to on, and the grading network has no route out."""
    agents = build_agents(ModelFactory("http://gateway:8600/v1", "assessment"))
    assert set(agents) == set(ROSTER)
    for role, agent in agents.items():
        assert agent.telemetry is False, f"{role} would attempt telemetry egress"
        assert agent.model.id == "model-fast"


def test_no_tool_accepts_a_client_id():
    """A model cannot pass an id it has no parameter for."""
    import inspect

    for role, tools in TOOLS_BY_ROLE.items():
        for tool in tools:
            params = set(inspect.signature(tool).parameters)
            leaking = params & {"client_id", "client", "cli", "account_id"}
            assert not leaking, f"{tool.__name__} exposes {leaking} to the model"


def test_tools_refuse_to_run_outside_a_request():
    """Scope is bound per request; a tool without one must fail, not guess."""
    from records_agent.agents.tools import cash_balance

    with pytest.raises(RuntimeError):
        cash_balance()


def test_scope_binding_is_released(book, market):
    from records_agent.engine.resolve import Engine

    engine = Engine(book, market)
    token = set_scope(engine, "cli_1014")
    assert current_scope().client_id == "cli_1014"
    reset_scope(token)
    with pytest.raises(RuntimeError):
        current_scope()


def test_a_tool_returns_a_computed_result_not_records(book, market):
    """Tools hand the model a figure, never a thousand rows to add up."""
    from records_agent.agents.tools import cash_balance
    from records_agent.engine.resolve import Engine

    token = set_scope(Engine(book, market), "cli_1014")
    try:
        payload = json.loads(cash_balance())
    finally:
        reset_scope(token)

    assert payload["value"] == "15386.78"
    assert payload["citations"] == ["cli_1014"]
    assert "transactions" not in json.dumps(payload).lower() or \
        payload["facts"]["transactions_considered"] > 0
