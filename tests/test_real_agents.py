"""The real-agent examples and integrations, run offline against fake models.

No API keys or network: the Claude API is a local fake server, the OpenAI
Agents SDK gets a fake Model, Codex is a fake executable that prints the
documented `codex exec --json` events, and Claude Agent SDK hooks are fed the
events Claude Code would send.
"""

import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from inspectai import lineage
from inspectai.lineage import Recorder, Run, list_runs

HERE = os.path.dirname(__file__)
REAL = os.path.join(HERE, "..", "examples", "real_agents")


def shape(calls):
    return [(c.agent, shape(c.children)) for c in calls]


def record(fn):
    rec = Recorder([])
    rec.start()
    try:
        fn()
    finally:
        rec.stop()
    return Run(rec.path)


# ---------------------------------------------------------------- Claude API


class FakeClaude(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        out = json.dumps({
            "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": f"answer to: {prompt[:30]}"}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_claude_api_agents_example(lw_home):
    pytest.importorskip("anthropic")
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeClaude)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home), ANTHROPIC_API_KEY="test",
               ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_port}")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "inspectai", "lineage", "run", "-q", "-a", "*Messages.create=claude call",
             os.path.join(REAL, "claude_api_agents.py")],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
    finally:
        server.shutdown()
    assert proc.returncode == 0, proc.stderr
    run = Run(list_runs()[-1])
    assert shape(run.roots) == [("orchestrator", [
        ("researcher", [("claude call", [])]),
        ("researcher", [("claude call", [])]),
        ("writer", [("claude call", [])]),
    ])]
    call = run.roots[0].children[0].children[0]
    assert "model='claude-opus-5-5'" in ", ".join(f"{k}={v}" for k, v in call.args.items())
    assert "max_tokens" in call.args and "top_k" not in call.args  # unset SDK options are left out


# ---------------------------------------------------------------- Claude Agent SDK


def test_claude_agent_sdk_hooks_build_the_tree(lw_home):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import HookMatcher

    from inspectai.integrations.claude_agent_sdk import ClaudeLineage, lineage_hooks

    hooks = lineage_hooks()
    assert all(isinstance(m, HookMatcher) for ms in hooks.values() for m in ms)
    assert {"PreToolUse", "SubagentStart", "SubagentStop", "Stop"} <= set(hooks)

    def session():
        tracker = ClaudeLineage("orchestrator")
        s = {"session_id": "abc123", "transcript_path": "", "cwd": "."}
        events = [
            {"hook_event_name": "UserPromptSubmit", "prompt": "write a brief"},
            {"hook_event_name": "PreToolUse", "tool_name": "Agent", "tool_use_id": "t1",
             "tool_input": {"subagent_type": "researcher", "prompt": "lithium-ion"}},
            {"hook_event_name": "SubagentStart", "agent_id": "a1", "agent_type": "researcher"},
            {"hook_event_name": "PreToolUse", "tool_name": "WebSearch", "tool_use_id": "t2",
             "tool_input": {"query": "lithium-ion cost"}, "agent_id": "a1", "agent_type": "researcher"},
            {"hook_event_name": "PostToolUse", "tool_name": "WebSearch", "tool_use_id": "t2",
             "tool_input": {}, "tool_response": "3 results", "agent_id": "a1"},
            {"hook_event_name": "SubagentStop", "agent_id": "a1", "agent_type": "researcher",
             "agent_transcript_path": "", "stop_hook_active": False, "last_assistant_message": "- falling"},
            {"hook_event_name": "PostToolUse", "tool_name": "Agent", "tool_use_id": "t1",
             "tool_input": {}, "tool_response": "- falling"},
            {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_use_id": "t3",
             "tool_input": {"command": "false"}},
            {"hook_event_name": "PostToolUseFailure", "tool_name": "Bash", "tool_use_id": "t3",
             "tool_input": {}, "error": "exit 1"},
            {"hook_event_name": "Stop", "stop_hook_active": False, "last_assistant_message": "the brief"},
        ]
        import asyncio

        for e in events:
            assert asyncio.run(tracker({**s, **e}, e.get("tool_use_id"), None)) == {}

    run = record(session)
    assert shape(run.roots) == [("orchestrator", [
        ("spawn researcher", [("researcher", [("WebSearch", [])])]),
        ("Bash", []),
    ])]
    root = run.roots[0]
    assert root.end["result"] == "the brief"
    assert root.children[1].end["error"] == "exit 1"
    assert root.children[0].children[0].children[0].args == {"query": "'lithium-ion cost'"}


# ---------------------------------------------------------------- OpenAI Agents SDK


def test_openai_agents_sdk_example_with_fake_model(lw_home):
    pytest.importorskip("agents")
    from agents import Agent, Runner, function_tool, set_trace_processors
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from agents.usage import Usage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    from inspectai.integrations.openai_agents import InspectaiProcessor

    def message(text):
        return ResponseOutputMessage(id="m", type="message", role="assistant", status="completed",
                                     content=[ResponseOutputText(type="output_text", text=text, annotations=[])])

    def call(name, args):
        return ResponseFunctionToolCall(id="f", call_id=f"c-{name}", type="function_call", name=name,
                                        arguments=json.dumps(args))

    class FakeModel(Model):
        def __init__(self, script):
            self.script = list(script)

        async def get_response(self, *args, **kwargs):
            return ModelResponse(output=[self.script.pop(0)], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return f"Order {order_id} shipped"

    orders = Agent(name="orders agent", instructions="x", tools=[lookup_order],
                   model=FakeModel([call("lookup_order", {"order_id": "1234"}), message("It shipped.")]))
    triage = Agent(name="triage agent", instructions="x", handoffs=[orders],
                   model=FakeModel([call("transfer_to_orders_agent", {})]))

    def go():
        set_trace_processors([InspectaiProcessor()])  # only ours: nothing is exported to OpenAI
        import asyncio

        result = asyncio.run(Runner.run(triage, "Where is my order 1234?"))
        assert result.final_output == "It shipped."

    run = record(go)
    tree = shape(run.roots)
    assert tree[0][0] == "Agent workflow"
    flat = json.dumps(tree)
    assert "triage agent" in flat and "orders agent" in flat
    assert "handoff \\u2192 orders agent" in flat or "handoff → orders agent" in flat
    tool = [c for c in run.calls.values() if c.agent == "lookup_order"][0]
    assert "1234" in tool.args["input"] and "shipped" in tool.end["result"]


# ---------------------------------------------------------------- Codex CLI


FAKE_CODEX = textwrap.dedent('''\
    #!{python}
    import json, sys
    assert sys.argv[1:3] == ["exec", "--json"], sys.argv
    for event in [
        {{"type": "thread.started", "thread_id": "t"}},
        {{"type": "turn.started"}},
        {{"type": "item.started", "item": {{"id": "item_1", "type": "command_execution", "command": "bash -lc ls", "status": "in_progress"}}}},
        {{"type": "item.completed", "item": {{"id": "item_1", "type": "command_execution", "command": "bash -lc ls", "aggregated_output": "README.md\\nsrc", "exit_code": 0, "status": "completed"}}}},
        {{"type": "item.completed", "item": {{"id": "item_2", "type": "reasoning", "text": "thinking"}}}},
        {{"type": "item.completed", "item": {{"id": "item_3", "type": "agent_message", "text": "Repo contains docs and src."}}}},
        {{"type": "turn.completed", "usage": {{"input_tokens": 1, "output_tokens": 1}}}},
    ]:
        print(json.dumps(event), flush=True)
''')


def test_codex_example_with_fake_cli(lw_home, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "codex"
    exe.write_text(FAKE_CODEX.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    if sys.platform == "win32":
        pytest.skip("fake executable is a POSIX script")
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home))
    proc = subprocess.run([sys.executable, "-m", "inspectai", "lineage", "run", "-q",
                           os.path.join(REAL, "codex_agent.py")], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=60, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert "Repo contains docs and src." in proc.stdout
    run = Run(list_runs()[-1])
    assert shape(run.roots) == [("orchestrator", [
        ("codex", [("command: bash -lc ls", []), ("message", [])]),
        ("codex reviewer", [("command: bash -lc ls", []), ("message", [])]),
    ])]
    assert run.roots[0].children[0].end["result"] == "Repo contains docs and src."
