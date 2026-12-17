"""Run the OpenAI Codex CLI as an agent and record what it does.

Codex runs as its own program, so inspectai reads its event stream
(``codex exec --json``) and records one node for the Codex run and one child
node per command, file change, tool call, web search and message.

    from inspectai.integrations.codex import run_codex
    answer = run_codex("Summarize the repo structure", cwd="path/to/repo")
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence

from .. import lineage


def _item_label(item: Dict[str, Any]) -> str:
    kind = item.get("type", "item")
    if kind == "command_execution":
        return f"command: {item.get('command', '')}"
    if kind == "agent_message":
        return "message"
    if kind in ("mcp_tool_call", "tool_call"):
        return f"tool {item.get('server', '')}.{item.get('tool', '')}".replace(" .", " ")
    return kind.replace("_", " ")


def _item_output(item: Dict[str, Any]) -> Any:
    for key in ("text", "aggregated_output", "output", "result", "changes", "query", "status"):
        if item.get(key) not in (None, ""):
            return item[key]
    return "done"


def run_codex(prompt: str, *, cwd: Optional[str] = None, args: Sequence[str] = (), name: str = "codex",
              executable: str = "codex", timeout: Optional[float] = None) -> str:
    """Run ``codex exec --json`` and record its steps. Returns Codex's final message.

    ``args`` are extra ``codex exec`` options, e.g. ``["--sandbox", "workspace-write"]``.
    Raises ``RuntimeError`` if Codex reports a failure.
    """
    exe = shutil.which(executable) or executable
    rec = lineage.ensure_recorder()
    root = rec.begin(name, "codex exec", {"prompt": prompt})
    nodes: Dict[str, Optional[int]] = {}
    final: List[str] = []
    errors: List[str] = []
    try:
        proc = subprocess.Popen([exe, "exec", "--json", *args, prompt], cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        rec.finish(root, error=f"could not start codex: {exc}")
        raise
    assert proc.stdout is not None
    for line in proc.stdout:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type", "")
        item = event.get("item") or {}
        item_id = item.get("id")
        if kind == "item.started" and item_id:
            nodes[item_id] = rec.begin(_item_label(item), f"codex {item.get('type')}", {}, parent=root)
        elif kind == "item.completed" and item_id:
            node = nodes.pop(item_id, None)
            if node is None and item.get("type") != "reasoning":
                node = rec.begin(_item_label(item), f"codex {item.get('type')}", {}, parent=root)
            failed = item.get("status") == "failed" or (item.get("exit_code") not in (None, 0))
            if failed:
                rec.finish(node, error=str(_item_output(item)))
            else:
                rec.finish(node, result=_item_output(item))
            if item.get("type") == "agent_message" and item.get("text"):
                final.append(item["text"])
        elif kind in ("turn.failed", "error"):
            errors.append(str(event.get("error") or event.get("message") or event))
    proc.wait(timeout=timeout)
    stderr = proc.stderr.read() if proc.stderr else ""
    for node in nodes.values():
        rec.finish(node, error="did not finish")
    answer = final[-1] if final else ""
    if proc.returncode != 0 or errors:
        message = "; ".join(errors) or stderr.strip()[-300:] or f"codex exited with {proc.returncode}"
        rec.finish(root, error=message)
        raise RuntimeError(message)
    rec.finish(root, result=answer)
    return answer
