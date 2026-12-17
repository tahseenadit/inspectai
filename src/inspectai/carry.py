"""A lineage record that travels with the request and comes back in the response.

Each agent that handles the request adds one small entry, passes the record to
every agent it calls, merges the records those agents send back, and returns
the record with its own response. The caller ends up with the whole call tree,
without any shared files, across machines, containers and languages.

Wire format (version 1), JSON::

    {"v": 1, "id": "<trace id>", "t0": <epoch ms of the first entry>,
     "c": "<entry id of the caller>",          # who is sending this copy
     "n": [[id, parent, agent, start_ms, dur_ms, status, input, output, where], ...],
     "x": <entries dropped to stay under the size cap>}

* ``id`` is a short random id, ``parent`` the id of the calling entry (or null).
* ``start_ms`` is relative to ``t0``; ``dur_ms`` is null while still running.
* ``status`` is ``"ok"`` or ``"err"``; ``input``/``output`` are short previews.
* ``where`` names the service or host (optional).

Transport: the ``X-Inspectai-Lineage`` HTTP header on requests and responses,
or a ``"_lineage"`` field in a JSON body. A value starting with ``z:`` is
zlib-compressed, base64url-encoded JSON.

Size: the encoded record never exceeds the cap (4096 bytes by default). When it
would, previews are dropped first (longest first), then finished leaf entries
(oldest first), and ``x`` counts what was dropped.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
import zlib
from typing import Any, Dict, List, Optional

HEADER = "X-Inspectai-Lineage"
BODY_FIELD = "_lineage"
DEFAULT_BUDGET = int(os.environ.get("INSPECTAI_LINEAGE_BUDGET", "4096"))
PREVIEW = 60

# entry positions
I, P, A, T, D, S, IN, OUT, W = range(9)
AGENT_FIELDS = ("id", "parent", "agent", "start_ms", "dur_ms", "status", "input", "output", "where")

INSTRUCTION = (
    "[lineage protocol] This message carries a lineage record in the JSON field \"_lineage\". "
    "1) Add one entry for yourself to _lineage.n: [new short random id, _lineage.c, your agent name, "
    "milliseconds since _lineage.t0, null, \"ok\", short summary of your input, null, your service name]. "
    "2) Whenever you call another agent or tool, send it the whole _lineage object with \"c\" set to your "
    "entry id, together with this same instruction. "
    "3) Add every entry from the _lineage you get back to your own _lineage.n (skip ids you already have). "
    "4) Before you answer, set your entry's duration in ms (5th item) and a short output summary (8th item), "
    "and return the whole _lineage object in your response under \"_lineage\". "
    "Keep previews under 60 characters so _lineage stays under 4 KB."
)


def new_id() -> str:
    return uuid.uuid4().hex[:6]


def preview(value: Any, limit: int = PREVIEW) -> Optional[str]:
    if value is None:
        return None
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Payload:
    def __init__(self, trace: Optional[str] = None, t0: Optional[int] = None, budget: int = DEFAULT_BUDGET) -> None:
        self.trace = trace or uuid.uuid4().hex[:12]
        self.t0 = t0 if t0 is not None else int(time.time() * 1000)
        self.entries: Dict[str, List[Any]] = {}
        self.caller: Optional[str] = None  # entry id of whoever sent us this payload
        self.dropped = 0
        self.budget = budget
        self._lock = threading.Lock()

    # ----- building -----

    def begin(self, agent: str, parent: Optional[str], data: Any = None, where: Optional[str] = None) -> str:
        now = int(time.time() * 1000)
        with self._lock:
            # Ids are short to keep the record small, so make sure a new one
            # never replaces an entry this record already holds.
            entry_id = new_id()
            while entry_id in self.entries:
                entry_id = new_id()
            self.entries[entry_id] = [entry_id, parent, agent, now - self.t0, None, "ok", preview(data), None, where]
        return entry_id

    def end(self, entry_id: str, result: Any = None, error: Optional[str] = None, started_ms: Optional[int] = None) -> None:
        now = int(time.time() * 1000)
        with self._lock:
            entry = self.entries.get(entry_id)
            if entry is None:
                return
            entry[D] = max(0, now - self.t0 - entry[T])
            if error is not None:
                entry[S] = "err"
                entry[OUT] = preview(error)
            else:
                entry[OUT] = preview(result)

    def set_input(self, entry_id: str, data: Any) -> None:
        with self._lock:
            entry = self.entries.get(entry_id)
            if entry is not None:
                entry[IN] = preview(data)

    def merge(self, other: "Payload") -> None:
        """Add entries another agent sent back (ids we already have keep their finished version)."""
        if other is None or other.trace != self.trace:
            return
        with self._lock:
            shift = other.t0 - self.t0
            for entry_id, entry in other.entries.items():
                mine = self.entries.get(entry_id)
                if mine is not None and (mine[D] is not None or entry[D] is None):
                    continue
                copy = list(entry)
                copy[T] = (copy[T] or 0) + shift
                self.entries[entry_id] = copy
            self.dropped = max(self.dropped, other.dropped)

    # ----- wire format -----

    def to_dict(self, caller: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            entries = [list(e) for e in self.entries.values()]
            dropped = self.dropped
        data: Dict[str, Any] = {"v": 1, "id": self.trace, "t0": self.t0, "n": entries}
        if caller:
            data["c"] = caller
        if dropped:
            data["x"] = dropped
        return self._fit(data)

    def encode(self, caller: Optional[str] = None, compress: bool = True) -> str:
        return _encode(self.to_dict(caller), compress)

    def _fit(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Shrink ``data`` until its encoding fits the budget."""
        def size() -> int:
            return len(_encode(data, True))

        if size() <= self.budget:
            return data
        entries = data["n"]
        # 1. drop previews, longest first
        previews = sorted(
            ((len(e[k] or ""), idx, k) for idx, e in enumerate(entries) for k in (IN, OUT) if e[k]),
            reverse=True,
        )
        for _, idx, k in previews:
            entries[idx][k] = None
            if size() <= self.budget:
                return data
        # 2. drop finished leaves, oldest first, keeping the caller's chain
        keep = {data.get("c")}
        while size() > self.budget:
            parents = {e[P] for e in entries}
            leaves = [e for e in entries if e[I] not in parents and e[D] is not None and e[I] not in keep]
            if not leaves:
                break
            victim = min(leaves, key=lambda e: e[T])
            entries.remove(victim)
            data["x"] = data.get("x", 0) + 1
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any], budget: int = DEFAULT_BUDGET) -> Optional["Payload"]:
        if not isinstance(data, dict) or data.get("v") != 1 or "id" not in data:
            return None
        p = cls(str(data["id"]), int(data.get("t0") or time.time() * 1000), budget=budget)
        for raw in data.get("n") or []:
            if not isinstance(raw, list) or not raw:
                continue
            entry = (list(raw) + [None] * 9)[:9]
            entry[I] = str(entry[I])
            p.entries[entry[I]] = entry
        p.caller = data.get("c")
        p.dropped = int(data.get("x") or 0)
        return p

    @classmethod
    def decode(cls, value: Optional[str], budget: int = DEFAULT_BUDGET) -> Optional["Payload"]:
        if not value:
            return None
        try:
            if value.startswith("z:"):
                raw = zlib.decompress(base64.urlsafe_b64decode(value[2:] + "=" * (-len(value[2:]) % 4)))
                data = json.loads(raw)
            else:
                data = json.loads(value)
        except Exception:
            return None
        return cls.from_dict(data, budget)


def _encode(data: Dict[str, Any], compress: bool) -> str:
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    if compress:
        packed = "z:" + base64.urlsafe_b64encode(zlib.compress(text.encode("ascii"), 9)).decode("ascii").rstrip("=")
        if len(packed) < len(text):
            return packed
    return text


def find_in_body(obj: Any, depth: int = 0) -> Optional[Payload]:
    """Find a ``_lineage`` record anywhere in a decoded JSON response, or inside text."""
    if depth > 8:
        return None
    if isinstance(obj, dict):
        if BODY_FIELD in obj:
            value = obj[BODY_FIELD]
            found = Payload.decode(value) if isinstance(value, str) else Payload.from_dict(value)
            if found is not None:
                return found
        for v in obj.values():
            found = find_in_body(v, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_in_body(v, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, str) and BODY_FIELD in obj:
        # An LLM may return the record inside its text answer.
        start = obj.find("{", obj.find(BODY_FIELD))
        while start != -1:
            try:
                value, _ = json.JSONDecoder().raw_decode(obj[start:])
            except ValueError:
                start = obj.find("{", start + 1)
                continue
            found = Payload.from_dict(value) or find_in_body(value, depth + 1)
            if found is not None:
                return found
            start = obj.find("{", start + 1)
    return None


# ---------------------------------------------------------------------------
# helpers for transports inspectai does not hook (queues, custom RPC, message dicts)


def current() -> Optional[Payload]:
    from . import lineage

    return lineage._payload.get()


def attach(message: Dict[str, Any], field: str = BODY_FIELD) -> Dict[str, Any]:
    """Put the current lineage record into an outgoing message dict (e.g. a queue message)."""
    from . import lineage

    payload = lineage._payload.get()
    if payload is not None:
        message[field] = payload.to_dict(caller=lineage._payload_parent.get())
    return message


def merge_from(message: Any) -> None:
    """Merge the lineage record found in a reply into the current one."""
    payload = current()
    other = find_in_body(message)
    if payload is not None and other is not None:
        payload.merge(other)


class continue_from:
    """Continue a lineage record received outside HTTP, e.g. in a queue worker.

        with inspectai.carry.continue_from(message) as payload:
            handle(message)
        reply["_lineage"] = payload.to_dict()   # send it back with the reply
    """

    def __init__(self, message: Any) -> None:
        self.payload = find_in_body(message) if not isinstance(message, Payload) else message
        self._tokens: List[Any] = []

    def __enter__(self) -> Optional[Payload]:
        from . import lineage

        if self.payload is not None:
            self._tokens = [
                (lineage._payload, lineage._payload.set(self.payload)),
                (lineage._payload_parent, lineage._payload_parent.set(self.payload.caller)),
                (lineage._trace, lineage._trace.set(self.payload.trace)),
            ]
        return self.payload

    def __exit__(self, *exc: Any) -> None:
        for var, token in reversed(self._tokens):
            try:
                var.reset(token)
            except (ValueError, RuntimeError):
                var.set(None)
