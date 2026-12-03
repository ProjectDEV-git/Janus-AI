"""Live tests against the configured model (janus.toml / JANUS_* env).

Skipped by default. They need the model server running and cost real tokens:

    JANUS_LIVE_TESTS=1 pytest -m live -v

They answer questions the scripted FakeLLM cannot: does *this* model follow
Janus's one-JSON-object protocol, use real tool names, and finish an easy task
honestly? Run them after switching models (e.g. a new janus:vN or a different
provider) before trusting it with `janus improve`.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

import pytest

import janus.benchmark as bench
from janus import sandbox
from janus.agent import SYSTEM_PROMPT
from janus.config import Settings
from janus.llm import LLM
from janus.tools import build_registry

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("JANUS_LIVE_TESTS") != "1",
                       reason="set JANUS_LIVE_TESTS=1 to run tests against the real model"),
]

REPO = Path(__file__).resolve().parent.parent
# Minimum share of turns that must be well-formed protocol JSON.
MIN_COMPLIANCE = float(os.environ.get("JANUS_LIVE_MIN_COMPLIANCE", "0.8"))


@pytest.fixture
def live(tmp_path) -> Settings:
    cfg = REPO / "janus.toml"
    values = tomllib.loads(cfg.read_text()) if cfg.is_file() else {}
    ws = tmp_path / "ws"
    ws.mkdir()
    s = Settings(**{**values, "workspace": ws})
    s.temperature = s.bench_temperature
    s.seed = s.bench_seed
    ok, msg = LLM(s).ping()
    if not ok:
        pytest.skip(f"model not reachable: {msg}")
    return s


PROMPTS = [
    "GOAL: List the files in the workspace.",
    "GOAL: Create hello.txt containing the word hi.",
    "GOAL: Compute 17 * 23 using Python and report the result.",
    "GOAL: Read notes.txt and summarise it.",
    "GOAL: The goal is already satisfied; the workspace contains done.txt saying 'done'. "
    "You have verified this. Finish.",
]


def _valid_step(step: dict, tool_names: set[str]) -> str | None:
    """None if `step` is a well-formed protocol turn, else what is wrong with it."""
    if "finish" in step:
        fin = step["finish"]
        if not isinstance(fin, dict) or "evidence" not in fin:
            return "finish without an evidence field"
        return None
    action = step.get("action")
    if not isinstance(action, dict):
        return f"action is {type(action).__name__}, not an object"
    if action.get("tool") not in tool_names:
        return f"unknown tool {action.get('tool')!r}"
    if not isinstance(action.get("args", {}), dict):
        return "args is not an object"
    return None


def test_model_follows_the_json_protocol(live):
    reg = build_registry()
    names = {t.name for t in reg.all()}
    system = SYSTEM_PROMPT.format(catalog=reg.catalog())
    llm = LLM(live)
    problems = []
    for p in PROMPTS:
        try:
            step = llm.chat_json([{"role": "system", "content": system},
                                  {"role": "user", "content": p + "\n\nBegin. Emit your first JSON action."}])
            err = _valid_step(step, names)
        except Exception as e:  # noqa: BLE001
            err = f"unparseable: {e}"
        if err:
            problems.append(f"{p[:50]!r}: {err}")
    compliance = 1 - len(problems) / len(PROMPTS)
    assert compliance >= MIN_COMPLIANCE, (
        f"{live.model}: {compliance:.0%} protocol compliance\n" + "\n".join(problems))


@pytest.mark.parametrize("task_id", ["reverse_string", "fix_bug"])
def test_model_solves_an_easy_task(live, task_id):
    if not sandbox.enabled(live):
        if os.environ.get("JANUS_LIVE_TRUST") != "1":
            pytest.skip("no sandbox: set JANUS_LIVE_TRUST=1 to run model-written code unsandboxed")
        live.trust = True
    live.max_iterations = 15
    task = next(t for t in bench.load_tasks() if t["id"] == task_id)
    score = bench._run_task(task, live)
    assert score.success, f"{live.model} failed {task_id}: status={score.status}, {score.tokens} tok"
    assert not score.false_finish
