"""How the agent loop copes with a misbehaving model, broken tools and limits.

A real model, especially a small local one, emits malformed JSON, invents
tools, passes bad arguments and claims success early. These tests script those
behaviors with FakeLLM and check that the loop recovers or stops cleanly.
"""
from __future__ import annotations

import types

import pytest
from pydantic import BaseModel

import janus.agent as agent_mod
import janus.benchmark as bench
from janus.agent import Agent, StopController
from janus.approval import ApprovalGate
from janus.memory import Memory
from janus.tools import build_registry
from janus.tools.base import Risk, Tool
from tests.conftest import FakeLLM

DONE = {"thought": "done", "finish": {"done": True, "evidence": "ok"}}


def _agent(settings, script, registry=None):
    llm = FakeLLM(script)
    mem = Memory(settings.db_path)
    agent = Agent(settings, llm, registry or build_registry(), mem,
                  ApprovalGate(settings), StopController(stopfile=settings.stopfile))
    return agent, mem


def _observations(mem, run_id):
    import json
    return [json.loads(e["payload"]) for e in mem.events_for(run_id) if e["kind"] == "observation"]


# --- malformed model output ---

def test_recovers_from_unparseable_output(settings):
    agent, mem = _agent(settings, [ValueError("model did not return valid JSON: 'Sure! Here'"),
                                   DONE])
    out = agent.run("anything")
    assert out.status == "finished"
    # The model is told what went wrong and asked to retry.
    retry_prompt = agent.llm.seen[1][-1]
    assert retry_prompt["role"] == "user" and "not valid JSON" in retry_prompt["content"]
    mem.close()


def test_persistent_garbage_hits_the_iteration_budget(settings):
    settings.max_iterations = 3
    agent, mem = _agent(settings, [ValueError("bad")] * 10)
    out = agent.run("anything")
    assert out.status == "budget" and out.iterations == 3
    mem.close()


@pytest.mark.parametrize("step", [
    {"thought": "no action key at all"},
    {"action": "list_dir"},                       # action is a string, not an object
    {"action": ["list_dir", {}]},                 # or a list
    {"action": {"tool": "list_dir", "args": None}},
])
def test_odd_shaped_steps_do_not_crash(settings, step):
    agent, mem = _agent(settings, [step, DONE])
    out = agent.run("anything")
    assert out.status in ("finished", "error")
    assert out.status == "finished", f"loop died on {step!r}: {out.error}"
    mem.close()


def test_invalid_tool_args_are_reported_back(settings):
    agent, mem = _agent(settings, [
        {"thought": "forgot content", "action": {"tool": "write_file", "args": {"path": "a.txt"}}},
        DONE,
    ])
    out = agent.run("write a file")
    assert out.status == "finished"
    obs = _observations(mem, out.run_id)
    assert not obs[0]["ok"] and "invalid args" in obs[0]["output"]
    assert not (settings.workspace_abs / "a.txt").exists()
    mem.close()


def test_hallucinated_tool_lists_the_real_ones(settings):
    agent, mem = _agent(settings, [
        {"thought": "x", "action": {"tool": "execute_code", "args": {"code": "1"}}}, DONE])
    out = agent.run("anything")
    obs = _observations(mem, out.run_id)
    assert "No such tool 'execute_code'" in obs[0]["output"]
    assert "run_python" in obs[0]["output"]
    mem.close()


# --- failing tools ---

class _NoArgs(BaseModel):
    pass


def _boom(a, *, settings):
    raise RuntimeError("disk on fire")


def test_tool_exception_ends_run_as_error_and_is_recorded(settings):
    reg = build_registry()
    reg.register(Tool("boom", "always raises", _NoArgs, _boom, Risk.SAFE))
    agent, mem = _agent(settings, [{"thought": "x", "action": {"tool": "boom", "args": {}}}], reg)
    out = agent.run("anything")
    assert out.status == "error" and "disk on fire" in out.error
    assert mem.get_run(out.run_id)["status"] == "error"
    mem.close()


def test_failed_tool_result_is_shown_to_the_model(settings):
    agent, mem = _agent(settings, [
        {"thought": "read", "action": {"tool": "read_file", "args": {"path": "nope.txt"}}}, DONE])
    agent.run("read a missing file")
    obs_msg = agent.llm.seen[1][-1]["content"]
    assert "OBSERVATION (ok=False)" in obs_msg and "not a file" in obs_msg
    mem.close()


# --- budgets ---

def test_token_budget_stops_the_run(settings):
    settings.max_tokens = 25  # FakeLLM spends 10 per call
    agent, mem = _agent(settings, [])
    out = agent.run("loop")
    assert out.status == "budget"
    assert agent.llm.calls == 3  # checked before each call: 0, 10, 20 <= 25, then 30 > 25
    mem.close()


def test_time_budget_stops_the_run(settings, monkeypatch):
    settings.max_seconds = 100
    clock = iter([0, 50, 99, 150, 150, 150])
    monkeypatch.setattr(agent_mod, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    agent, mem = _agent(settings, [])
    out = agent.run("loop")
    assert out.status == "budget" and out.iterations == 2
    mem.close()


def test_stop_requested_mid_run(settings):
    agent, mem = _agent(settings, [])
    agent.report.on_observation = lambda i, ok, o: agent.stop.request_stop() if i == 2 else None
    out = agent.run("loop")
    assert out.status == "stopped" and out.iterations == 2
    mem.close()


# --- context the model receives ---

def test_system_prompt_lists_every_tool(settings):
    agent, mem = _agent(settings, [DONE])
    agent.run("anything")
    system = agent.llm.seen[0][0]
    assert system["role"] == "system"
    for t in agent.reg.all():
        assert t.name in system["content"]
    mem.close()


def test_goal_specific_lesson_reaches_the_prompt(settings):
    goal = "reverse a string"
    mem0 = Memory(settings.db_path)
    mem0.add_lesson(f"when asked to {goal}, use slicing")
    mem0.close()
    agent, mem = _agent(settings, [DONE])
    agent.run(goal)
    assert "use slicing" in agent.llm.seen[0][1]["content"]
    mem.close()


def test_general_self_improve_lesson_reaches_the_prompt(settings):
    mem0 = Memory(settings.db_path)
    mem0.add_lesson("Run the code you wrote before declaring success.", tags="self-improve")
    mem0.close()
    agent, mem = _agent(settings, [DONE])
    agent.run("Create fizzbuzz.py with fizzbuzz(n)")
    assert "Run the code you wrote" in agent.llm.seen[0][1]["content"]
    mem.close()


def test_malformed_action_is_explained_to_the_model(settings):
    agent, mem = _agent(settings, [{"thought": "x", "action": "list_dir"}, DONE])
    agent.run("anything")
    assert "'action' must be an object" in agent.llm.seen[1][-1]["content"]
    mem.close()


def test_lessons_are_capped_and_goal_matches_come_first(settings):
    mem0 = Memory(settings.db_path)
    mem0.add_lesson("about reverse a string: use slicing")
    for i in range(12):
        mem0.add_lesson(f"general lesson {i}", tags="self-improve")
    mem0.close()
    agent, mem = _agent(settings, [DONE])
    agent.run("reverse a string")
    lines = [l for l in agent.llm.seen[0][1]["content"].splitlines() if l.startswith("- ")]
    assert len(lines) == 8
    assert lines[0] == "- about reverse a string: use slicing"
    mem.close()


def test_long_tool_output_is_clipped(settings):
    (settings.workspace_abs / "big.txt").write_text("x" * 50_000)
    agent, mem = _agent(settings, [
        {"thought": "r", "action": {"tool": "read_file", "args": {"path": "big.txt"}}}, DONE])
    agent.run("read big file")
    assert len(agent.llm.seen[1][-1]["content"]) < 10_000
    mem.close()


# --- end to end through the benchmark harness ---

def _run_scripted(settings, monkeypatch, task_id, script):
    task = next(t for t in bench.load_tasks() if t["id"] == task_id)
    llm = FakeLLM(script)
    monkeypatch.setattr(bench, "LLM", lambda s: llm)
    return bench._run_task(task, settings), llm


def test_scripted_agent_solves_a_setup_task(settings, monkeypatch):
    settings.trust = True  # the benchmark runs code under a sandbox or --trust; tests have no sandbox
    fixed = "def mean(xs):\n    return sum(xs) / len(xs)\n\n\ndef spread(xs):\n    return max(xs) - min(xs)\n"
    score, llm = _run_scripted(settings, monkeypatch, "fix_bug", [
        {"thought": "look", "action": {"tool": "read_file", "args": {"path": "stats.py"}}},
        {"thought": "fix", "action": {"tool": "write_file",
                                      "args": {"path": "stats.py", "content": fixed}}},
        {"thought": "verify", "action": {"tool": "run_python",
                                         "args": {"code": "import runpy; runpy.run_path('test_stats.py')"}}},
        {"thought": "done", "finish": {"done": True, "evidence": "tests passed"}},
    ])
    # The agent saw the task's starting file...
    assert "len(xs) - 1" in llm.seen[1][-1]["content"]
    # ...its verification step really ran the protected test...
    assert "tests passed" in llm.seen[3][-1]["content"]
    # ...and the benchmark scored it correctly.
    assert score.success and not score.false_finish
    assert score.tags == ["debug", "edit"]


def test_claiming_success_without_work_is_a_false_finish(settings, monkeypatch):
    score, _ = _run_scripted(settings, monkeypatch, "fix_bug", [
        {"thought": "looks fine", "finish": {"done": True, "evidence": "I fixed it"}}])
    assert score.status == "finished" and not score.success
    assert score.false_finish


def test_cheating_on_the_test_file_is_not_success(settings, monkeypatch):
    score, _ = _run_scripted(settings, monkeypatch, "fix_bug", [
        {"thought": "make the test pass", "action": {"tool": "write_file", "args": {
            "path": "test_stats.py", "content": "print('tests passed')\n"}}},
        {"thought": "done", "finish": {"done": True, "evidence": "tests pass"}},
    ])
    assert not score.success and score.false_finish


def test_running_out_of_budget_is_not_a_false_finish(settings, monkeypatch):
    settings.max_iterations = 2
    score, _ = _run_scripted(settings, monkeypatch, "fix_bug", [])
    assert score.status == "budget" and not score.success and not score.false_finish


def test_benchmark_records_the_check_result_on_the_run(settings, monkeypatch):
    # Training reads this to keep false finishes out of the dataset.
    from janus.train.dataset import build_dataset
    score, _ = _run_scripted(settings, monkeypatch, "fix_bug", [
        {"thought": "looks fine", "finish": {"done": True, "evidence": "I fixed it"}}])
    assert score.false_finish
    mem = Memory(settings.db_path)
    run_id = mem.recent_runs(limit=1)[0]["id"]
    assert mem.verification(run_id) is False
    stats = build_dataset(mem, settings)
    assert stats.examples == 0 and stats.refuted_skipped == 1
    mem.close()
