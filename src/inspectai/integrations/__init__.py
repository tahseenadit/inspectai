"""Lineage for agents that run outside Python's call stack.

* ``claude_agent_sdk``: Claude Agent SDK (Claude Code) subagents and tool calls, through SDK hooks.
* ``openai_agents``: OpenAI Agents SDK agents, tools and handoffs, through its tracing processors.
* ``codex``: OpenAI Codex CLI runs (``codex exec --json``), one node per command, edit and tool call.
"""
