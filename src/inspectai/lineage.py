"""Record which agent calls which, with what data, and show it as a tree.

An "agent call" is a call to any Python function or method you choose, either
by pattern (``inspectai lineage run -a "*Agent.run" script.py``) or with the
``@inspectai.agent`` decorator. For every call we record:

* who called it (the enclosing agent call, tracked with a context variable so
  it stays right across ``asyncio`` tasks, threads and thread pools),
* its arguments and return value (or exception), shortened with ``reprlib``,
* start time, duration, and process memory / CPU time before and after.

Events are appended to ``~/.inspectai/runs/<run-id>.jsonl``, one run per process.
"""

from __future__ import annotations

import contextvars
import fnmatch
import functools
import inspect
import itertools
import json
import os
import reprlib
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .registry import ensure_home, home

DEFAULT_PATTERNS = [
    "*Agent.run",
    "*Agent.arun",
    "*Agent.invoke",
    "*Agent.ainvoke",
    "*Agent.__call__",
    "*Agent.step",
]

_current: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("inspectai_agent_call", default=None)
# Set while handling a traced request (see webtrace.py): the trace id, and the
# call in another process that sent the request ("<run id>:<call id>").
_trace: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("inspectai_trace", default=None)
_remote_parent: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("inspectai_remote_parent", default=None)
# The lineage record carried inside the request (carry.Payload), and our current entry in it.
_payload: contextvars.ContextVar[Any] = contextvars.ContextVar("inspectai_payload", default=None)
_payload_parent: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("inspectai_payload_parent", default=None)
_recorder: Optional["Recorder"] = None
_decorated_codes: set = set()

_CO_ASYNC = inspect.CO_COROUTINE | inspect.CO_GENERATOR | inspect.CO_ASYNC_GENERATOR | inspect.CO_ITERABLE_COROUTINE


def runs_dir() -> str:
    return os.path.join(home(), "runs")


def agents_config_path() -> str:
    return os.path.join(home(), "agents.json")


# ---------------------------------------------------------------------------
# formatting helpers


def make_repr(max_len: int) -> reprlib.Repr:
    r = reprlib.Repr()
    r.maxstring = max_len
    r.maxother = max_len
    r.maxlist = r.maxtuple = r.maxset = r.maxdict = 8
    r.maxlevel = 4
    return r


def _friendly(value: Any) -> Any:
    """Show model responses from the Anthropic and OpenAI SDKs as their text, not their full repr."""
    try:
        name = type(value).__name__
        if name in ("Message", "BetaMessage", "ParsedMessage", "ParsedBetaMessage"):
            text = "".join(getattr(b, "text", "") for b in value.content if getattr(b, "type", "") == "text")
            return f"[{value.stop_reason}] {text}" if value.stop_reason not in (None, "end_turn") else text
        if name in ("Response", "ParsedResponse") and hasattr(value, "output_text"):
            return value.output_text
        if name in ("ChatCompletion", "ParsedChatCompletion") and value.choices:
            return value.choices[0].message.content
    except Exception:
        pass
    return value


def safe_repr(value: Any, rep: reprlib.Repr) -> str:
    try:
        return rep.repr(value)
    except Exception as exc:  # a broken __repr__ must not break the program
        return f"<unrepresentable {type(value).__name__}: {exc!r}>"


def agent_label(func_qualname: str, self_obj: Any = None) -> str:
    if self_obj is not None:
        name = getattr(self_obj, "name", None)
        if isinstance(name, str) and name:
            return name
        return type(self_obj).__name__
    return func_qualname


def code_args(code: Any, local_vars: Dict[str, Any]) -> Dict[str, Any]:
    n = code.co_argcount + code.co_kwonlyargcount
    if code.co_flags & inspect.CO_VARARGS:
        n += 1
    if code.co_flags & inspect.CO_VARKEYWORDS:
        n += 1
    names = code.co_varnames[:n]
    return {name: local_vars[name] for name in names if name in local_vars}


# ---------------------------------------------------------------------------
# recording


class Recorder:
    def __init__(self, patterns: Sequence[str] = (), max_len: int = 200, run_id: Optional[str] = None,
                 measure: bool = True, only_traced: bool = False, trace_all: bool = False,
                 web: bool = True, files: bool = True) -> None:
        self.patterns = list(patterns)
        self.files = files  # False: only fill the in-request lineage record, write no run files
        # only_traced: record only calls made while handling a traced request.
        # trace_all: give every incoming web request a trace, not just those sent by inspectai.
        self.only_traced = only_traced
        self.trace_all = trace_all
        self.web = web
        self.max_len = max_len
        self._measure = measure
        self.rep = make_repr(max_len)
        self.pid = os.getpid()
        self._lock = threading.Lock()
        self._new_run(run_id)
        self._match_cache: Dict[Any, Optional[str]] = {}
        self._labels: Dict[Any, str] = {}
        self._explicit: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
        self.backend: Optional[str] = None
        self._tool_id: Optional[int] = None
        self._patched: List[Tuple[Any, str, Any]] = []

    def _new_run(self, run_id: Optional[str] = None) -> None:
        self.pid = os.getpid()
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + f"-{self.pid}-{os.urandom(2).hex()}"
        ensure_home()
        os.makedirs(runs_dir(), exist_ok=True)
        self.path = os.path.join(runs_dir(), f"{self.run_id}.jsonl")
        self._ids = itertools.count(1)
        self._open: Dict[Any, Tuple[int, Any, Dict[str, Any]]] = {}  # frame -> (call id, token, start info)
        self._header_written = False
        self._started_at = time.time()
        self._proc = None
        if self._measure:
            try:
                import psutil

                self._proc = psutil.Process(self.pid)
            except Exception:
                self._proc = None

    def _after_fork(self) -> None:
        # Forked workers (gunicorn, multiprocessing) get their own run file and ids.
        if _recorder is self:
            self._lock = threading.Lock()
            self._new_run()

    def _write_header(self) -> None:
        # Written lazily so processes that never call an agent leave no run file.
        self._header_written = True
        if not self.files:
            return
        self.write({"type": "run", "run": self.run_id, "pid": self.pid, "argv": sys.argv[:12],
                    "patterns": self.patterns, "t": self._started_at})

    # ----- output -----

    def write(self, event: Dict[str, Any]) -> None:
        data = (json.dumps(event, separators=(",", ":"), default=str) + "\n").encode("utf-8")
        with self._lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)

    def _usage(self) -> Dict[str, Any]:
        if self._proc is None:
            return {}
        try:
            mem = self._proc.memory_info().rss
            cpu = self._proc.cpu_times()
            return {"rss": mem, "cpu_time": cpu.user + cpu.system}
        except Exception:
            return {}

    # ----- call start / end, shared by every backend -----

    def start_call(self, agent: str, fn: str, args: Dict[str, Any]) -> Optional[Tuple[int, Any, Dict[str, Any]]]:
        trace = _trace.get()
        if self.only_traced and trace is None:
            return None
        if not self._header_written and self.files:
            self._write_header()
        call_id = next(self._ids)
        parent = _current.get()
        token = _current.set(call_id)
        info = {"t0": time.perf_counter(), **self._usage()}
        task = None
        try:
            import asyncio

            current_task = asyncio.current_task() if _loop_running() else None
            task = current_task.get_name() if current_task is not None else None
        except Exception:
            task = None
        event: Dict[str, Any] = {
            "type": "call", "run": self.run_id, "id": call_id, "parent": parent, "agent": agent, "fn": fn,
            "args": {k: safe_repr(v, self.rep) for k, v in args.items()},
            "t": time.time(), "thread": threading.current_thread().name, "task": task,
            "pid": self.pid, "rss": info.get("rss"),
        }
        if trace is not None:
            event["trace"] = trace
            if parent is None and _remote_parent.get():
                event["remote_parent"] = _remote_parent.get()
        payload = _payload.get()
        if payload is not None:
            summary = ", ".join(f"{k}={v}" for k, v in event["args"].items())
            entry = payload.begin(agent, _payload_parent.get(), summary, where=service_name() if parent is None else None)
            info["pentry"] = entry
            info["ptoken"] = _payload_parent.set(entry)
            info["payload"] = payload
        if self.files:
            self.write(event)
        return call_id, token, info

    def end_call(self, call_id: int, token: Any, info: Dict[str, Any], result: Any = None,
                 error: Optional[BaseException] = None, parent: Optional[int] = None,
                 raw_result: bool = False) -> None:
        if token is not _NoToken:
            try:
                _current.reset(token)
            except (ValueError, RuntimeError):
                _current.set(parent)  # ended in another context (e.g. a cancelled task)
        payload = info.get("payload")
        if payload is not None:
            if error is not None:
                payload.end(info["pentry"], error=f"{type(error).__name__}: {error}")
            else:
                payload.end(info["pentry"], result=result)
            if info.get("ptoken") is not None:
                try:
                    _payload_parent.reset(info["ptoken"])
                except (ValueError, RuntimeError):
                    _payload_parent.set(None)
        if not self.files:
            return
        usage = self._usage()
        event: Dict[str, Any] = {
            "type": "return", "run": self.run_id, "id": call_id, "t": time.time(),
            "duration": time.perf_counter() - info["t0"],
        }
        if isinstance(error, _UnwoundByException):
            event["error"] = "raised an exception (its type is only recorded on Python 3.12+)"
        elif isinstance(error, _ExplicitError):
            event["error"] = _clip(str(error), self.max_len)
        elif error is not None:
            event["error"] = f"{type(error).__name__}: {safe_repr(str(error), self.rep)}"
        else:
            event["result"] = _clip(str(result), self.max_len) if raw_result else safe_repr(_friendly(result), self.rep)
        if "late_args" in info:
            event["args"] = info["late_args"]
        if "rss" in usage and "rss" in info:
            event["rss"] = usage["rss"]
            event["rss_delta"] = usage["rss"] - info["rss"]
        if "cpu_time" in usage and "cpu_time" in info:
            event["cpu_time"] = round(usage["cpu_time"] - info["cpu_time"], 4)
        self.write(event)

    # ----- pattern matching -----

    def match(self, code: Any, frame: Any) -> Optional[str]:
        try:
            return self._match_cache[code]
        except KeyError:
            pass
        result = None
        if code not in _decorated_codes and self.patterns:
            qual = _qualname(code, frame)
            module = frame.f_globals.get("__name__", "")
            full = f"{module}.{qual}" if module else qual
            for pat in self.patterns:
                # "PATTERN=label" shows matching calls under that name
                glob, _, label = pat.partition("=")
                if fnmatch.fnmatchcase(qual, glob) or fnmatch.fnmatchcase(full, glob):
                    result = full
                    if label:
                        self._labels[code] = label
                    break
        self._match_cache[code] = result
        return result

    def _begin_frame(self, frame: Any, fn: str) -> None:
        code = frame.f_code
        local_vars = frame.f_locals
        args = code_args(code, local_vars)
        self_obj = args.pop("self", None)
        args.pop("cls", None)
        # Drop "argument not given" sentinels (SDK methods have dozens of optional keyword arguments).
        args = {k: v for k, v in args.items() if type(v).__name__ not in _SENTINELS}
        label = self._labels.get(code) or agent_label(_qualname(code, frame), self_obj)
        parent = _current.get()
        started = self.start_call(label, fn, args)
        if started is None:
            return
        call_id, token, info = started
        info["parent"] = parent
        self._open[frame] = (call_id, token, info)

    # ----- explicit API, for integrations that see events rather than Python calls -----

    def begin(self, agent: str, fn: str, args: Dict[str, Any], parent: Optional[int] = None) -> Optional[int]:
        """Record the start of a call whose parent is given explicitly (None: the current call).

        Used for agents that run outside Python's call stack: Claude Code subagents seen through
        hooks, OpenAI Agents SDK spans, Codex events. Returns a call id for :meth:`finish`.
        The caller's context is left unchanged.
        """
        ctx = contextvars.copy_context()
        started = ctx.run(self._begin_in, agent, fn, args, parent)
        if started is None:
            return None
        call_id, _token, info = started
        info.pop("ptoken", None)
        with self._lock:
            self._explicit[call_id] = (None, info)
        return call_id

    def _begin_in(self, agent: str, fn: str, args: Dict[str, Any], parent: Optional[int]) -> Any:
        # Runs in a copied context, so setting the parent here never leaks to the caller.
        if parent is not None:
            _current.set(parent)
            payload_parent = self._explicit.get(parent, (None, {}))[1].get("pentry")
            if payload_parent:
                _payload_parent.set(payload_parent)
        return self.start_call(agent, fn, args)

    def finish(self, call_id: Optional[int], result: Any = None, error: Any = None,
               args: Optional[Dict[str, Any]] = None) -> None:
        """End a call from :meth:`begin`. ``args`` replaces its arguments if they were only known at the end."""
        if call_id is None:
            return
        with self._lock:
            entry = self._explicit.pop(call_id, None)
        if entry is None:
            return
        _, info = entry
        if args:
            info["late_args"] = {k: safe_repr(v, self.rep) for k, v in args.items()}
            payload = info.get("payload")
            if payload is not None:
                payload.set_input(info["pentry"], ", ".join(f"{k}={v}" for k, v in info["late_args"].items()))
        info.setdefault("ptoken", None)
        err = error if (error is None or isinstance(error, BaseException)) else _ExplicitError(str(error))
        self.end_call(call_id, _NoToken, info, result=result, error=err,
                      raw_result=isinstance(result, str))

    def _finish_frame(self, frame: Any, result: Any = None, error: Optional[BaseException] = None) -> None:
        entry = self._open.pop(frame, None)
        if entry is None:
            return
        call_id, token, info = entry
        self.end_call(call_id, token, info, result=result, error=error, parent=info.get("parent"))

    # ----- install -----

    def start(self) -> str:
        global _recorder
        _recorder = self
        self._started_at = time.time()
        self._patch_threads()
        if hasattr(os, "register_at_fork") and not getattr(self, "_fork_registered", False):
            os.register_at_fork(after_in_child=self._after_fork)
            self._fork_registered = True
        if self.web:
            from . import webtrace

            webtrace.install()
        if self.patterns:
            if hasattr(sys, "monitoring") and self._start_monitoring():
                self.backend = "monitoring"
            else:
                self._start_profile()
                self.backend = "setprofile"
        else:
            self.backend = "decorator-only"
        return self.backend

    def stop(self) -> None:
        global _recorder
        if self.backend == "monitoring" and self._tool_id is not None:
            mon = sys.monitoring
            mon.set_events(self._tool_id, 0)
            for code in [c for c, m in self._match_cache.items() if m]:
                try:
                    mon.set_local_events(self._tool_id, code, 0)
                except Exception:
                    pass
            for ev in (mon.events.PY_START, mon.events.PY_RETURN, mon.events.PY_UNWIND):
                mon.register_callback(self._tool_id, ev, None)
            mon.free_tool_id(self._tool_id)
            self._tool_id = None
        elif self.backend == "setprofile":
            sys.setprofile(None)
            threading.setprofile(None)  # type: ignore[arg-type]
        # Close calls still open (program exiting inside an agent).
        for frame in list(self._open):
            call_id, token, info = self._open.pop(frame)
            self.write({"type": "return", "run": self.run_id, "id": call_id, "t": time.time(),
                        "duration": time.perf_counter() - info["t0"], "error": "unfinished at exit"})
        if self._patched:
            _thread_patches_release()
        self._patched.clear()
        if _recorder is self:
            _recorder = None
        self.backend = None

    def _start_monitoring(self) -> bool:
        mon = sys.monitoring
        tool_id = None
        for candidate in (4, 3, 5, mon.PROFILER_ID):
            try:
                mon.use_tool_id(candidate, "inspectai-lineage")
                tool_id = candidate
                break
            except ValueError:
                continue
        if tool_id is None:
            return False
        self._tool_id = tool_id
        ev = mon.events
        DISABLE = mon.DISABLE
        getframe = sys._getframe

        def py_start(code, offset):
            frame = getframe(1)
            fn = self.match(code, frame)
            if fn is None:
                return DISABLE
            mon.set_local_events(tool_id, code, ev.PY_RETURN)
            try:
                self._begin_frame(frame, fn)
            except Exception:
                pass
            return None

        def py_return(code, offset, retval):
            if not self._match_cache.get(code):
                return DISABLE
            try:
                self._finish_frame(getframe(1), result=retval)
            except Exception:
                pass
            return None

        def py_unwind(code, offset, exc):
            if self._match_cache.get(code):
                try:
                    self._finish_frame(getframe(1), error=exc)
                except Exception:
                    pass

        mon.register_callback(tool_id, ev.PY_START, py_start)
        mon.register_callback(tool_id, ev.PY_RETURN, py_return)
        mon.register_callback(tool_id, ev.PY_UNWIND, py_unwind)
        mon.set_events(tool_id, ev.PY_START | ev.PY_UNWIND)
        return True

    def _start_profile(self) -> None:
        """Python 3.10/3.11 fallback. Tracks plain functions; async ones need @inspectai.agent."""

        def profiler(frame, event, arg):
            if event == "call":
                code = frame.f_code
                if code.co_flags & _CO_ASYNC:
                    return
                fn = self.match(code, frame)
                if fn is not None:
                    self._begin_frame(frame, fn)
            elif event == "return" and frame in self._open:
                # The profiler can't see exceptions; a frame that stopped anywhere
                # but a return instruction is being unwound by one.
                if _stopped_at_return(frame):
                    self._finish_frame(frame, result=arg)
                else:
                    self._finish_frame(frame, error=_UnwoundByException("raised an exception"))

        threading.setprofile(profiler)
        sys.setprofile(profiler)

    def _patch_threads(self) -> None:
        _thread_patches_acquire()
        self._patched.append((None, "threads", None))


_patch_lock = threading.Lock()
_patch_users = 0
_patch_originals: List[Tuple[Any, str, Any]] = []


def _thread_patches_acquire() -> None:
    """Carry the current agent call into threads and thread pools as their parent.

    Reference counted, so several recorders (e.g. one from `lineage run` and one
    from an integration) never wrap the same methods twice.
    """
    global _patch_users
    import concurrent.futures

    with _patch_lock:
        _patch_users += 1
        if _patch_users > 1:
            return
        original_start = threading.Thread.start
        # _bootstrap_inner wraps run(), so this also covers Thread subclasses that override run().
        inner_name = "_bootstrap_inner" if hasattr(threading.Thread, "_bootstrap_inner") else "run"
        original_inner = getattr(threading.Thread, inner_name)

        def start(thread_self, *a, **kw):
            thread_self._inspectai_ctx = contextvars.copy_context()
            return original_start(thread_self, *a, **kw)

        def inner(thread_self, *a, **kw):
            ctx = getattr(thread_self, "_inspectai_ctx", None)
            if ctx is None:
                return original_inner(thread_self, *a, **kw)
            thread_self._inspectai_ctx = None
            return ctx.run(original_inner, thread_self, *a, **kw)

        original_submit = concurrent.futures.ThreadPoolExecutor.submit

        def submit(pool_self, fn, /, *args, **kwargs):
            ctx = contextvars.copy_context()
            return original_submit(pool_self, ctx.run, fn, *args, **kwargs)

        for owner, attr, new in (
            (threading.Thread, "start", start),
            (threading.Thread, inner_name, inner),
            (concurrent.futures.ThreadPoolExecutor, "submit", submit),
        ):
            _patch_originals.append((owner, attr, getattr(owner, attr)))
            setattr(owner, attr, new)


def _thread_patches_release() -> None:
    global _patch_users
    with _patch_lock:
        if _patch_users == 0:
            return
        _patch_users -= 1
        if _patch_users == 0:
            for owner, attr, original in reversed(_patch_originals):
                setattr(owner, attr, original)
            _patch_originals.clear()


class _UnwoundByException(Exception):
    pass


class _ExplicitError(Exception):
    pass


class _NoTokenType:
    pass


_NoToken = _NoTokenType()
_SENTINELS = {"NotGiven", "Omit", "_Missing", "Missing", "NotGivenOr"}


_RETURN_OPS = None


def _stopped_at_return(frame: Any) -> bool:
    global _RETURN_OPS
    import dis

    if _RETURN_OPS is None:
        _RETURN_OPS = {dis.opmap[n] for n in ("RETURN_VALUE", "RETURN_CONST") if n in dis.opmap}
    try:
        return frame.f_code.co_code[frame.f_lasti] in _RETURN_OPS
    except (IndexError, AttributeError):
        return True


def _qualname(code: Any, frame: Any) -> str:
    qual = getattr(code, "co_qualname", None)  # Python 3.11+
    if qual:
        return qual
    owner = frame.f_locals.get("self") if code.co_argcount else None
    if owner is not None:
        return f"{type(owner).__name__}.{code.co_name}"
    cls = frame.f_locals.get("cls") if code.co_argcount else None
    if isinstance(cls, type):
        return f"{cls.__name__}.{code.co_name}"
    return code.co_name


def service_name() -> str:
    name = os.environ.get("INSPECTAI_SERVICE")
    if name:
        return name
    import socket

    try:
        return socket.gethostname()
    except Exception:
        return "?"


def payload_view(payload: Any) -> "Trace":
    """Turn a carried lineage record into a tree that build_tree() can draw."""
    from .carry import AGENT_FIELDS

    view = Trace.__new__(Trace)
    view.trace_id = payload.trace
    view.since = 0.0
    view.info = {"argv": [f"trace {payload.trace}"]}
    view.calls = {}
    view.roots = []
    view._positions = {}
    view.carried = payload
    for entry in payload.entries.values():
        e = dict(zip(AGENT_FIELDS, entry))
        event = {
            "id": e["id"], "run": "", "parent": None,
            "remote_parent": f":{e['parent']}" if e["parent"] else None,
            "agent": e["agent"] or "?", "fn": e["where"] or "",
            "args": {"": e["input"]} if e["input"] else {},
            "t": (payload.t0 + (e["start_ms"] or 0)) / 1000.0,
        }
        call = Call(event)
        call.pid = None
        if e["dur_ms"] is not None:
            end: Dict[str, Any] = {"duration": e["dur_ms"] / 1000.0}
            if e["status"] == "err":
                end["error"] = e["output"] or "error"
            else:
                end["result"] = e["output"] or ""
            call.end = end
        view.calls[call.key] = call
    view._link()
    return view


def _loop_running() -> bool:
    try:
        import asyncio

        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def active() -> Optional[Recorder]:
    return _recorder


# ---------------------------------------------------------------------------
# decorator


def agent(name: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a function or method as an agent call. Costs nothing unless recording is on.

        @inspectai.agent()
        def run(self, task): ...

        @inspectai.agent("planner")
        async def plan(goal): ...
    """

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        code = getattr(func, "__code__", None)
        if code is not None:
            _decorated_codes.add(code)
        fn_name = f"{func.__module__}.{func.__qualname__}"
        sig = inspect.signature(func)

        def describe(args: tuple, kwargs: dict) -> Tuple[str, Dict[str, Any]]:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                values = dict(bound.arguments)
            except TypeError:
                values = {"args": args, "kwargs": kwargs}
            self_obj = values.pop("self", None)
            values.pop("cls", None)
            return name or agent_label(func.__qualname__, self_obj), values

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                rec = _recorder
                if rec is None:
                    return await func(*args, **kwargs)
                label, values = describe(args, kwargs)
                parent = _current.get()
                started = rec.start_call(label, fn_name, values)
                if started is None:
                    return await func(*args, **kwargs)
                call_id, token, info = started
                try:
                    result = await func(*args, **kwargs)
                except BaseException as exc:
                    rec.end_call(call_id, token, info, error=exc, parent=parent)
                    raise
                rec.end_call(call_id, token, info, result=result, parent=parent)
                return result

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            rec = _recorder
            if rec is None:
                return func(*args, **kwargs)
            label, values = describe(args, kwargs)
            parent = _current.get()
            started = rec.start_call(label, fn_name, values)
            if started is None:
                return func(*args, **kwargs)
            call_id, token, info = started
            try:
                result = func(*args, **kwargs)
            except BaseException as exc:
                rec.end_call(call_id, token, info, error=exc, parent=parent)
                raise
            rec.end_call(call_id, token, info, result=result, parent=parent)
            return result

        return wrapper

    return decorate


# ---------------------------------------------------------------------------
# reading runs back


class Call:
    def __init__(self, event: Dict[str, Any]) -> None:
        self.id: int = event["id"]
        self.run: str = event.get("run", "")
        self.key = f"{self.run}:{self.id}"
        self.parent: Optional[int] = event.get("parent")
        self.parent_key: Optional[str] = (
            f"{self.run}:{self.parent}" if self.parent is not None else event.get("remote_parent")
        )
        self.trace: Optional[str] = event.get("trace")
        self.pid: Optional[int] = event.get("pid")
        self.agent: str = event.get("agent", "?")
        self.fn: str = event.get("fn", "?")
        self.args: Dict[str, str] = event.get("args") or {}
        self.t: float = event.get("t", 0.0)
        self.thread: Optional[str] = event.get("thread")
        self.task: Optional[str] = event.get("task")
        self.rss: Optional[int] = event.get("rss")
        self.end: Optional[Dict[str, Any]] = None
        self.children: List["Call"] = []

    @property
    def finished(self) -> bool:
        return self.end is not None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id, "agent": self.agent, "fn": self.fn, "args": self.args, "start": self.t,
            "thread": self.thread, "task": self.task,
        }
        if self.end:
            for key in ("duration", "result", "error", "rss_delta", "cpu_time"):
                if key in self.end:
                    out[key] = self.end[key]
        out["calls"] = [c.to_dict() for c in self.children]
        return out


class Run:
    def __init__(self, path: str) -> None:
        self.path = path
        self.info: Dict[str, Any] = {}
        self.calls: Dict[int, Call] = {}
        self.roots: List[Call] = []
        self._pos = 0
        self.refresh()

    @property
    def id(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    def refresh(self) -> bool:
        """Read events appended since the last call. Returns True if anything changed."""
        changed = False
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self._pos)
                data = fh.read()
        except OSError:
            return False
        if not data:
            return False
        complete, _, _rest = data.rpartition("\n")
        if not complete and not data.endswith("\n"):
            return False
        self._pos += len((complete + "\n").encode("utf-8"))
        for line in complete.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            changed = True
            kind = event.get("type")
            if kind == "run":
                self.info = event
            elif kind == "call":
                call = Call(event)
                self.calls[call.id] = call
                parent = self.calls.get(call.parent) if call.parent is not None else None
                (parent.children if parent else self.roots).append(call)
            elif kind == "return":
                call = self.calls.get(event.get("id"))
                if call is not None:
                    call.end = event
                    if event.get("args"):
                        call.args = event["args"]
        return changed

    @property
    def start(self) -> float:
        return self.info.get("t") or (self.roots[0].t if self.roots else 0.0)


class Trace:
    """Every recorded call that belongs to one trace, across processes and services."""

    def __init__(self, trace_id: str, since: float = 0.0) -> None:
        self.trace_id = trace_id
        self.since = since
        self.info: Dict[str, Any] = {"argv": [f"trace {trace_id}"]}
        self.calls: Dict[str, Call] = {}
        self.roots: List[Call] = []
        self._positions: Dict[str, int] = {}
        self.refresh()

    @property
    def id(self) -> str:
        return self.trace_id

    @property
    def start(self) -> float:
        return min((c.t for c in self.calls.values()), default=0.0)

    def refresh(self) -> bool:
        changed = False
        needle = f'"trace":"{self.trace_id}"'
        for path in list_runs():
            try:
                if os.path.getmtime(path) < self.since - 1:
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(self._positions.get(path, 0))
                    data = fh.read()
            except OSError:
                continue
            complete, sep, _ = data.rpartition("\n")
            if not sep:
                continue
            self._positions[path] = self._positions.get(path, 0) + len((complete + "\n").encode("utf-8"))
            for line in complete.splitlines():
                if '"type":"return"' in line:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    call = self.calls.get(f"{event.get('run', '')}:{event.get('id')}")
                    if call is not None:
                        call.end = event
                        if event.get("args"):
                            call.args = event["args"]
                        changed = True
                elif needle in line:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("type") == "call":
                        call = Call(event)
                        self.calls[call.key] = call
                        changed = True
        if changed:
            self._link()
        return changed

    def _link(self) -> None:
        for call in self.calls.values():
            call.children = []
        self.roots = []
        for call in sorted(self.calls.values(), key=lambda c: c.t):
            parent = self.calls.get(call.parent_key) if call.parent_key else None
            (parent.children if parent else self.roots).append(call)

    @property
    def finished(self) -> bool:
        return bool(self.calls) and all(c.end is not None for c in self.calls.values())


def recent_traces(limit: int = 20) -> List[Tuple[str, float, str]]:
    """(trace id, first seen, first call) for traces in recent run files, newest last."""
    seen: Dict[str, Tuple[float, str]] = {}
    for path in list_runs()[-200:]:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"trace":"' not in line or '"type":"call"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    trace = event.get("trace")
                    if trace and (trace not in seen or event.get("t", 0) < seen[trace][0]):
                        seen[trace] = (event.get("t", 0.0), f"{event.get('agent')} {event.get('fn')}")
        except OSError:
            continue
    items = sorted(((k, v[0], v[1]) for k, v in seen.items()), key=lambda x: x[1])
    return items[-limit:]


def list_runs() -> List[str]:
    try:
        names = [n for n in os.listdir(runs_dir()) if n.endswith(".jsonl")]
    except OSError:
        return []
    paths = [os.path.join(runs_dir(), n) for n in names]
    return sorted(paths, key=os.path.getmtime)


def find_run(ref: Optional[str]) -> Optional[str]:
    if ref and os.path.isfile(ref):
        return ref
    runs = list_runs()
    if not runs:
        return None
    if not ref or ref == "latest":
        return runs[-1]
    matches = [p for p in runs if os.path.basename(p).startswith(ref) or ref in os.path.basename(p)]
    return matches[-1] if matches else None


# ---------------------------------------------------------------------------
# rendering


def _fmt_args(args: Dict[str, str], width: int) -> str:
    text = ", ".join(f"{k}={v}" if k else str(v) for k, v in args.items())
    return text if len(text) <= width else text[: width - 1] + "…"


def _short_fn(fn: str) -> str:
    if " " in fn or "/" in fn:  # "POST /tasks", "GET http://…": not a Python name
        return fn
    parts = fn.rsplit(".", 2)
    return ".".join(parts[-2:]) if len(parts) > 1 else fn


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def build_tree(run: Any, full: bool = False, width: int = 70) -> Any:
    from rich.text import Text
    from rich.tree import Tree

    from .viewer import fmt_bytes, fmt_seconds

    info = run.info
    title = Text()
    title.append("agent calls", style="bold cyan")
    if isinstance(run, Trace):
        title.append(f"  trace {run.id}", style="dim")
        carried = getattr(run, "carried", None)
        if carried is not None:
            size = len(carried.encode())
            title.append(f"  (carried in the response: {len(carried.entries)} entries, {size} bytes", style="dim")
            title.append(f", {carried.dropped} dropped to fit)" if carried.dropped else ")", style="dim")
    else:
        title.append(f"  run {run.id}", style="dim")
        if info.get("argv"):
            title.append(f"  {' '.join(info['argv'])}", style="dim")
    root = Tree(title)

    def add(node: Any, call: Call) -> None:
        line = Text()
        offset = call.t - run.start if run.start else 0.0
        line.append(f"+{offset:7.3f}s ", style="dim")
        line.append(call.agent, style="bold magenta" if call.parent is None else "bold")
        line.append(f" {_short_fn(call.fn)}", style="dim")
        if not full:
            line.append(f"({_fmt_args(call.args, width)})")
        end = call.end
        if end is None:
            line.append("  running…", style="yellow")
        else:
            if "error" in end:
                line.append(f"  ✗ {_clip(end['error'], width)}", style="red")
            elif not full:
                line.append(f"  → {_clip(end.get('result', ''), width)}", style="green")
            line.append(f"  {fmt_seconds(end.get('duration'))}", style="cyan")
            if end.get("rss_delta") is not None:
                line.append(f"  mem {fmt_bytes(end['rss_delta'], signed=True)}", style="dim")
            if end.get("cpu_time") is not None:
                line.append(f"  cpu {end['cpu_time']:.2f}s", style="dim")
        where = call.task or (call.thread if call.thread and call.thread != "MainThread" else None)
        if where:
            line.append(f"  [{where}]", style="dim")
        if call.parent is None and getattr(call, "pid", None):
            line.append(f"  pid {call.pid}", style="dim")
        child = node.add(line)
        if full:
            for k, v in call.args.items():
                child.add(Text(f"arg {k} = {v}", style="dim"))
            if end is not None and "result" in end:
                child.add(Text(f"result = {end['result']}", style="green"))
        for c in call.children:
            add(child, c)

    for call in run.roots:
        add(root, call)
    if not run.roots:
        root.add(Text("no agent calls recorded yet", style="dim"))
    return root


def timeline_lines(run: Any) -> List[str]:
    """Flat, time-ordered list of every call and return (``--timeline``)."""
    events: List[Tuple[float, str]] = []
    for call in run.calls.values():
        parent = run.calls.get(call.parent_key) if call.parent_key else None
        if parent is None and call.parent is not None:
            parent = run.calls.get(call.parent)
        caller = parent.agent if parent else "(top level)"
        events.append((call.t, f"{caller} → {call.agent}  {_fmt_args(call.args, 90)}"))
        if call.end:
            outcome = call.end.get("error") or f"returned {_clip(call.end.get('result', ''), 70)}"
            events.append((call.end.get("t", call.t), f"{call.agent} → {caller}  {outcome}"))
    events.sort(key=lambda e: e[0])
    start = run.start
    return [f"+{t - start:8.3f}s  {text}" for t, text in events]


# ---------------------------------------------------------------------------
# hook support


ENV_CONFIG = "INSPECTAI_LINEAGE"


def load_agent_config() -> Optional[Dict[str, Any]]:
    """Settings for the start-up hook: from $INSPECTAI_LINEAGE (lineage serve) or agents.json (lineage watch)."""
    env = os.environ.get(ENV_CONFIG)
    if env:
        try:
            data = json.loads(env)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    try:
        with open(agents_config_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("patterns") is not None else None


def save_agent_config(patterns: Sequence[str], max_len: int = 200) -> None:
    ensure_home()
    with open(agents_config_path(), "w", encoding="utf-8") as fh:
        json.dump({"patterns": list(patterns), "max_len": max_len}, fh, indent=2)


def clear_agent_config() -> bool:
    try:
        os.unlink(agents_config_path())
        return True
    except OSError:
        return False


def start_from_config() -> Optional[Recorder]:
    """Called by the start-up hook when ``inspectai lineage watch`` is on."""
    config = load_agent_config()
    if not config or _recorder is not None:
        return None
    rec = Recorder(config["patterns"], max_len=int(config.get("max_len", 200)),
                   only_traced=bool(config.get("only_traced")), trace_all=bool(config.get("trace_all")),
                   files=bool(config.get("files", True)))
    rec.start()
    import atexit

    atexit.register(rec.stop)
    return rec


def ensure_recorder(**kwargs: Any) -> Recorder:
    """The active recorder, or a new one (files on, no patterns) for integrations used without `lineage run`."""
    rec = _recorder
    if rec is None:
        import atexit

        rec = Recorder(kwargs.pop("patterns", []), **kwargs)
        rec.start()
        atexit.register(rec.stop)
        atexit.register(lambda: sys.stderr.write(
            f"inspectai: agent calls recorded; see them with: inspectai lineage show {rec.run_id}\n")
            if rec._header_written else None)
    return rec
