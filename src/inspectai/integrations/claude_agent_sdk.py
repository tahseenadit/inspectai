"""Record Claude Agent SDK runs: the main agent, each subagent, and every tool call.

Subagents and tools run inside the Claude Code process, not in your Python code,
so inspectai cannot see them by tracing Python calls. The SDK's hooks report
them to Python instead; :func:`lineage_hooks` turns those reports into lineage.

    from claude_agent_sdk import ClaudeAgentOptions, query
    from inspectai.integrations.claude_agent_sdk import lineage_hooks

    options = ClaudeAgentOptions(agents={...}, hooks=lineage_hooks())
    async for message in query(prompt="...", options=options):
        ...

Run the script with ``inspectai lineage run script.py`` (or plain ``python``;
a run is then recorded on its own and its id printed at exit).
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from .. import lineage

SPAWN_TOOLS = {"Agent", "Task"}  # the tool Claude Code uses to start a subagent


class ClaudeLineage:
    """Turns Claude Agent SDK hook events into agent calls."""

    def __init__(self, name: str = "claude", tools: bool = True) -> None:
        self.name = name
        self.tools = tools
        self.rec = lineage.ensure_recorder()
        self.parent = lineage._current.get()  # the agent/function that started this query, if recorded
        self._lock = threading.Lock()
        self._roots: Dict[str, int] = {}  # session id -> main agent call
        self._tools: Dict[str, int] = {}  # tool_use_id -> call
        self._subagents: Dict[str, int] = {}  # agent_id -> call
        self._pending_spawns: List[int] = []  # Agent tool calls waiting for their SubagentStart

    def _root(self, data: Dict[str, Any]) -> Optional[int]:
        session = data.get("session_id", "")
        with self._lock:
            root = self._roots.get(session)
            if root is None:
                root = self.rec.begin(self.name, "claude_agent_sdk.query", {"session": session[:8]}, parent=self.parent)
                if root is not None:
                    self._roots[session] = root
            return root

    def _owner(self, data: Dict[str, Any]) -> Optional[int]:
        agent_id = data.get("agent_id")
        if agent_id and agent_id in self._subagents:
            return self._subagents[agent_id]
        return self._root(data)

    async def __call__(self, data: Dict[str, Any], tool_use_id: Optional[str], context: Any) -> Dict[str, Any]:
        try:
            self.handle(data)
        except Exception:
            pass  # never interfere with the agent
        return {}

    def handle(self, data: Dict[str, Any]) -> None:
        event = data.get("hook_event_name")
        if event == "UserPromptSubmit":
            self._root(data)
        elif event == "PreToolUse":
            tool = data.get("tool_name", "?")
            if tool not in SPAWN_TOOLS and not self.tools:
                return
            call = self.rec.begin(
                tool if tool not in SPAWN_TOOLS else f"spawn {data.get('tool_input', {}).get('subagent_type', 'subagent')}",
                f"tool {tool}", dict(data.get("tool_input") or {}), parent=self._owner(data),
            )
            if call is not None:
                self._tools[data.get("tool_use_id", "")] = call
                if tool in SPAWN_TOOLS:
                    self._pending_spawns.append(call)
        elif event in ("PostToolUse", "PostToolUseFailure"):
            call = self._tools.pop(data.get("tool_use_id", ""), None)
            if call is not None and call in self._pending_spawns:
                self._pending_spawns.remove(call)
            if event == "PostToolUse":
                self.rec.finish(call, result=data.get("tool_response"))
            else:
                self.rec.finish(call, error=str(data.get("error") or "tool failed"))
        elif event == "SubagentStart":
            parent = self._pending_spawns[0] if self._pending_spawns else self._root(data)
            call = self.rec.begin(data.get("agent_type") or "subagent", "subagent",
                                  {"agent_id": data.get("agent_id")}, parent=parent)
            if call is not None:
                self._subagents[data.get("agent_id", "")] = call
        elif event == "SubagentStop":
            call = self._subagents.pop(data.get("agent_id", ""), None)
            self.rec.finish(call, result=data.get("last_assistant_message") or "done")
        elif event == "Stop":
            with self._lock:
                root = self._roots.pop(data.get("session_id", ""), None)
            self.rec.finish(root, result=data.get("last_assistant_message") or "done")


EVENTS = ("UserPromptSubmit", "PreToolUse", "PostToolUse", "PostToolUseFailure", "SubagentStart",
          "SubagentStop", "Stop")


def lineage_hooks(name: str = "claude", tools: bool = True, existing: Optional[Dict[str, list]] = None) -> Dict[str, list]:
    """Hooks for ``ClaudeAgentOptions(hooks=...)`` that record the agent tree.

    ``tools=False`` records only the main agent and its subagents. Pass your own
    hooks as ``existing`` to keep them.
    """
    from claude_agent_sdk import HookMatcher

    recorder = ClaudeLineage(name, tools)
    hooks: Dict[str, list] = {k: list(v) for k, v in (existing or {}).items()}
    for event in EVENTS:
        hooks.setdefault(event, []).append(HookMatcher(matcher=None, hooks=[recorder]))
    return hooks
