"""
End-to-end graph tests with a scripted planner and stubbed generator / validator / KG.
These pin the control flow the paper describes: retries happen, the validator runs, the
generator sees earlier attempts, and the attempt budget is respected.
"""
import asyncio
import itertools

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import src.agent.builder as builder_mod
from src.agent.builder import SparqlAgentBuilder
from src.agent.outcome import select_final_attempt
from src.config.run_config import RunConfig
from src.tools.tools import ValidationResult

ANSWER = {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "uri", "value": "http://www.wikidata.org/entity/Q1"}}]}}
EMPTY = {"head": {"vars": ["x"]}, "results": {"bindings": []}}
ASK_FALSE = {"head": {}, "boolean": False}


class ScriptedPlanner:
    """Always asks for the tool, like a well-behaved planner."""

    def __init__(self):
        self.counter = itertools.count()
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        return AIMessage(content="", tool_calls=[
            {"name": "generate_sparql_query", "args": {"question": "q"}, "id": f"call_{next(self.counter)}"}])


@pytest.fixture
def harness(monkeypatch):
    calls = {"generate": [], "validate": 0, "retrieve": 0}
    script = {"results": [], "verdicts": []}

    async def fake_generate(question, examples, candidates, llm, use_retrieval, previous_attempts="", max_rows=0):
        calls["generate"].append({"previous_attempts": previous_attempts, "use_retrieval": use_retrieval})
        result = script["results"].pop(0)
        error = "Syntax Error: x" if result == "error" else None
        return {"sparql": f"SELECT {len(calls['generate'])}", "reasoning": "", "prompt_kind": "rag",
                "result": None if error else result, "error": error, "is_valid_syntax": error is None}

    async def fake_validate(question, results, llm):
        calls["validate"] += 1
        ok = script["verdicts"].pop(0)
        return ValidationResult(reasoning="ok" if ok else "wrong entity type", is_valid=ok)

    async def fake_labels(ids, lang):
        return {}

    async def fake_retrieval(self, state):
        calls["retrieve"] += 1
        return {"candidates": "cands", "examples": "ex"}

    monkeypatch.setattr(builder_mod, "get_sparql_query", fake_generate)
    monkeypatch.setattr(builder_mod, "validate_results", fake_validate)
    monkeypatch.setattr(builder_mod, "get_labels", fake_labels)
    monkeypatch.setattr(SparqlAgentBuilder, "retrieval_node", fake_retrieval)

    def run(results, verdicts=(), **cfg):
        script["results"] = list(results)
        script["verdicts"] = list(verdicts)
        config = RunConfig(model="fake", **cfg)
        agent = SparqlAgentBuilder(ScriptedPlanner(), None, config).compile()
        state = asyncio.run(agent.ainvoke({
            "messages": [HumanMessage(content="task")], "original_question": "q", "mode": config.mode,
        }, config={"recursion_limit": 100}))
        return state, calls

    return run


def test_retry_then_validator_rejects_then_accepts(harness):
    state, calls = harness([EMPTY, "error", ANSWER, ANSWER], verdicts=[False, True])
    assert len(state["attempt_records"]) == 4
    assert calls["validate"] == 2
    final = select_final_attempt(state["attempt_records"], state["validations"])
    assert final["index"] == 3
    # The generator sees what went wrong before.
    assert calls["generate"][0]["previous_attempts"] == ""
    assert "returned no results" in calls["generate"][1]["previous_attempts"]
    assert "Syntax Error" in calls["generate"][2]["previous_attempts"]
    assert "wrong entity type" in calls["generate"][3]["previous_attempts"]


def test_attempt_budget_is_respected(harness):
    state, calls = harness([EMPTY] * 10, max_attempts=3)
    assert len(state["attempt_records"]) == 3
    assert calls["validate"] == 0


def test_without_validator_first_answer_ends_the_run(harness):
    state, calls = harness([EMPTY, ANSWER, ANSWER], use_validator=False)
    assert len(state["attempt_records"]) == 2
    assert calls["validate"] == 0


def test_ask_false_goes_to_validator_not_retry(harness):
    state, calls = harness([ASK_FALSE], verdicts=[True])
    assert len(state["attempt_records"]) == 1
    assert calls["validate"] == 1


def test_rejected_on_last_attempt_ends(harness):
    state, calls = harness([ANSWER, ANSWER], verdicts=[False, False], max_attempts=2)
    assert len(state["attempt_records"]) == 2
    assert calls["validate"] == 2


def test_retrieval_runs_once_in_full_mode(harness):
    state, calls = harness([EMPTY, EMPTY, ANSWER], verdicts=[True])
    assert calls["retrieve"] == 1
    assert all(g["use_retrieval"] for g in calls["generate"])


def test_zero_shot_skips_retrieval(harness):
    state, calls = harness([ANSWER], verdicts=[True], mode="zero_shot")
    assert calls["retrieve"] == 0
    assert not calls["generate"][0]["use_retrieval"]
