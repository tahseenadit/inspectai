"""Record OpenAI Agents SDK runs: agents, tools, handoffs (and optionally model calls).

The Agents SDK reports every step as a tracing span. :func:`install` adds a
processor that turns those spans into inspectai lineage, next to the SDK's own
tracing (which keeps working).

    from inspectai.integrations import openai_agents
    openai_agents.install()
    result = await Runner.run(triage_agent, "...")
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional

from .. import lineage

try:
    from agents.tracing import TracingProcessor
except ImportError:  # pragma: no cover - the SDK is optional
    TracingProcessor = object  # type: ignore[misc,assignment]


class InspectaiProcessor(TracingProcessor):  # type: ignore[misc]
    def __init__(self, model_calls: bool = False) -> None:
        self.model_calls = model_calls
        self.rec = lineage.ensure_recorder()
        self.parent = lineage._current.get()
        self._lock = threading.Lock()
        self._nodes: Dict[str, Optional[int]] = {}  # span or trace id -> call id (None: not shown)
        self._parents: Dict[str, Optional[str]] = {}  # span id -> parent span id

    # ----- helpers -----

    def _visible_parent(self, parent_id: Optional[str], trace_id: str) -> Optional[int]:
        seen = 0
        while parent_id is not None and seen < 100:
            node = self._nodes.get(parent_id)
            if node is not None:
                return node
            parent_id = self._parents.get(parent_id)
            seen += 1
        return self._nodes.get(trace_id) or self.parent

    def _describe(self, data: Any) -> Optional[tuple]:
        kind = getattr(data, "type", "")
        if kind == "agent":
            return data.name, "agent", {}
        if kind == "function":
            return data.name, "tool", {"input": data.input} if data.input else {}
        if kind == "handoff":
            return "handoff", "handoff", {}  # recorded when it ends, once the target agent is known
        if kind in ("mcp_tools", "mcp_list_tools"):
            return f"mcp list tools ({getattr(data, 'server', '')})", "mcp", {}
        if kind == "guardrail":
            return f"guardrail {data.name}", "guardrail", {}
        if kind in ("generation", "response") and self.model_calls:
            model = getattr(data, "model", None) or "model"
            return f"model call", str(model), {}
        if kind == "custom":
            return data.name, "custom", dict(getattr(data, "data", {}) or {})
        return None

    # ----- TracingProcessor -----

    def on_trace_start(self, trace: Any) -> None:
        with self._lock:
            self._nodes[trace.trace_id] = self.rec.begin(
                getattr(trace, "name", None) or "agent workflow", "openai agents trace", {}, parent=self.parent)

    def on_trace_end(self, trace: Any) -> None:
        with self._lock:
            node = self._nodes.pop(trace.trace_id, None)
        self.rec.finish(node, result="done")

    def on_span_start(self, span: Any) -> None:
        with self._lock:
            self._parents[span.span_id] = span.parent_id
            described = self._describe(span.span_data)
            if described is not None and described[1] == "handoff":
                self._nodes[span.span_id] = None
                return
            if described is None:
                self._nodes[span.span_id] = None
                return
            label, fn, args = described
            self._nodes[span.span_id] = self.rec.begin(
                label, fn, args, parent=self._visible_parent(span.parent_id, span.trace_id))

    def on_span_end(self, span: Any) -> None:
        data = span.span_data
        if getattr(data, "type", "") == "handoff":
            with self._lock:
                self._nodes.pop(span.span_id, None)
                parent = self._visible_parent(span.parent_id, span.trace_id)
                self._parents.pop(span.span_id, None)
            node = self.rec.begin(f"handoff → {data.to_agent}", "handoff", {"from": data.from_agent}, parent=parent)
            self.rec.finish(node, result=f"to {data.to_agent}")
            return
        with self._lock:
            node = self._nodes.pop(span.span_id, None)
            self._parents.pop(span.span_id, None)
        if node is None:
            return
        data = span.span_data
        error = getattr(span, "error", None)
        if error:
            message = error.get("message") if isinstance(error, dict) else str(error)
            self.rec.finish(node, error=message or "error")
            return
        output = getattr(data, "output", None)
        late = {"input": data.input} if getattr(data, "type", "") == "function" and data.input else None
        self.rec.finish(node, result=str(output) if output is not None else "done", args=late)

    def shutdown(self) -> None:
        pass

    def force_flush(self) -> None:
        pass


def install(model_calls: bool = False) -> InspectaiProcessor:
    """Add the inspectai processor to the Agents SDK's tracing. Returns it."""
    from agents import add_trace_processor

    processor = InspectaiProcessor(model_calls=model_calls)
    add_trace_processor(processor)
    return processor
