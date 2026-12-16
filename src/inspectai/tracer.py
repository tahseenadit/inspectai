"""Detect when execution enters and leaves the watched line ranges.

Two backends:

* ``sys.monitoring`` (Python 3.12+). Line events are switched on only for code
  objects from the watched files whose lines overlap a watched range, so the
  rest of the program runs at full speed.
* ``sys.settrace`` (Python 3.9-3.11, or ``INSPECTAI_BACKEND=settrace``). A
  global trace function is called on every Python function call, which slows
  call-heavy programs down noticeably.

Leaving the range means: the frame that entered runs a line outside the range,
returns, yields, or (checked by the sampler) is no longer on the stack because
an exception unwound it. Calls made from inside the range, into any file,
count as inside.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from .monitor import Monitor
from .registry import Watch, normalize_file

_TOOL_NAME = "inspectai"


def _code_line_span(code: Any) -> Tuple[int, int]:
    lines = [line for _, _, line in code.co_lines() if line is not None] if hasattr(code, "co_lines") else []
    if not lines:
        first = code.co_firstlineno
        return first, first
    return min(min(lines), code.co_firstlineno), max(lines)


class Tracer:
    def __init__(self, watches: List[Watch], monitor: Monitor) -> None:
        self.monitor = monitor
        self.by_file: Dict[str, List[Watch]] = {}
        for w in watches:
            self.by_file.setdefault(w.file, []).append(w)
        self._file_cache: Dict[str, Optional[List[Watch]]] = {}
        self._code_cache: Dict[Any, Optional[List[Watch]]] = {}
        self.backend: Optional[str] = None
        self._tool_id: Optional[int] = None

    #: sys.monitoring backend: after a line has fired this many times without
    #: changing anything, silence it until the next enter/leave.
    SILENCE_AFTER = 200

    # ----- matching -----

    def watches_for_file(self, filename: str) -> Optional[List[Watch]]:
        try:
            return self._file_cache[filename]
        except KeyError:
            pass
        result = None
        if filename and not filename.startswith("<"):
            result = self.by_file.get(normalize_file(filename))
        self._file_cache[filename] = result
        return result

    def watches_for_code(self, code: Any) -> Optional[List[Watch]]:
        try:
            return self._code_cache[code]
        except KeyError:
            pass
        result = None
        watches = self.watches_for_file(code.co_filename)
        if watches:
            lo, hi = _code_line_span(code)
            hits = [w for w in watches if w.start <= hi and w.end >= lo]
            result = hits or None
        self._code_cache[code] = result
        return result

    # ----- shared event logic -----

    def on_line(self, watches: List[Watch], frame: Any, line: int) -> Tuple[bool, bool]:
        """Handle a line event. Returns ``(changed, redundant)``.

        ``changed`` means we entered or left a range. ``redundant`` means this
        line location can be silenced until the next change without missing
        anything (used by the sys.monitoring backend to get hot loops back to
        full speed).
        """
        mon = self.monitor
        changed = False
        redundant = True
        for w in watches:
            entered = mon.entered_frame(w.id)
            if w.start <= line <= w.end:
                if entered is None:
                    mon.enter(w.id, frame)
                    changed = True
                    redundant = False
            elif entered is not None:
                redundant = False
                if entered is frame or not _is_ancestor(entered, frame):
                    mon.leave(w.id)
                    changed = True
        return changed, redundant

    def on_exit_frame(self, watches: List[Watch], frame: Any) -> bool:
        mon = self.monitor
        changed = False
        for w in watches:
            if mon.entered_frame(w.id) is frame:
                mon.leave(w.id)
                changed = True
        return changed

    # ----- install / uninstall -----

    def start(self, backend: Optional[str] = None) -> str:
        backend = backend or os.environ.get("INSPECTAI_BACKEND") or ""
        if backend != "settrace" and hasattr(sys, "monitoring"):
            if self._start_monitoring():
                self.backend = "monitoring"
                return self.backend
        self._start_settrace()
        self.backend = "settrace"
        return self.backend

    def stop(self) -> None:
        if self.backend == "monitoring" and self._tool_id is not None:
            mon = sys.monitoring
            mon.set_events(self._tool_id, 0)
            for code in self._code_cache:
                try:
                    mon.set_local_events(self._tool_id, code, 0)
                except Exception:
                    pass
            mon.register_callback(self._tool_id, mon.events.PY_START, None)
            mon.register_callback(self._tool_id, mon.events.LINE, None)
            mon.register_callback(self._tool_id, mon.events.PY_RETURN, None)
            mon.register_callback(self._tool_id, mon.events.PY_YIELD, None)
            mon.free_tool_id(self._tool_id)
            self._tool_id = None
        elif self.backend == "settrace":
            sys.settrace(None)
            threading.settrace(None)  # type: ignore[arg-type]
        self.backend = None

    # ----- sys.monitoring backend (3.12+) -----

    def _start_monitoring(self) -> bool:
        mon = sys.monitoring
        tool_id = None
        for candidate in (mon.PROFILER_ID, 5, 4, 3):
            try:
                mon.use_tool_id(candidate, _TOOL_NAME)
                tool_id = candidate
                break
            except ValueError:
                continue
        if tool_id is None:
            return False
        self._tool_id = tool_id
        ev = mon.events
        DISABLE = mon.DISABLE
        local_events = ev.LINE | ev.PY_RETURN | ev.PY_YIELD
        getframe = sys._getframe
        threshold = self.SILENCE_AFTER
        counts: Dict[Tuple[Any, int], int] = {}
        silenced = [False]
        restart_lock = threading.Lock()

        def restart() -> None:
            # Bring silenced line events back so the next enter/leave is seen.
            with restart_lock:
                if silenced[0]:
                    silenced[0] = False
                    counts.clear()
                    mon.restart_events()

        self.monitor.on_forced_leave = restart

        def py_start(code, offset):
            watches = self.watches_for_code(code)
            if watches is None:
                return DISABLE
            self.monitor.prepare()
            mon.set_local_events(tool_id, code, local_events)
            return DISABLE

        def line(code, line_number):
            watches = self.watches_for_code(code)
            if watches is None:
                return DISABLE
            changed, redundant = self.on_line(watches, getframe(1), line_number)
            if changed:
                if silenced[0]:
                    restart()
                return None
            if redundant:
                key = (code, line_number)
                n = counts.get(key, 0) + 1
                counts[key] = n
                if n > threshold:
                    silenced[0] = True
                    return DISABLE
            return None

        def py_exit(code, offset, retval):
            watches = self.watches_for_code(code)
            if watches is None:
                return DISABLE
            if self.on_exit_frame(watches, getframe(1)) and silenced[0]:
                restart()
            return None

        mon.register_callback(tool_id, ev.PY_START, py_start)
        mon.register_callback(tool_id, ev.LINE, line)
        mon.register_callback(tool_id, ev.PY_RETURN, py_exit)
        mon.register_callback(tool_id, ev.PY_YIELD, py_exit)
        mon.set_events(tool_id, ev.PY_START)
        # Code that is already running (e.g. the module that called inspectai.watch())
        # never gets a PY_START, so switch it on by hand.
        frame = getframe(1)
        while frame is not None:
            if self.watches_for_code(frame.f_code) is not None:
                self.monitor.prepare()
                mon.set_local_events(tool_id, frame.f_code, local_events)
            frame = frame.f_back
        return True

    # ----- sys.settrace backend -----

    def _start_settrace(self) -> None:
        def local(frame, event, arg):
            watches = self.watches_for_code(frame.f_code)
            if watches is None:
                return None
            if event == "line":
                self.on_line(watches, frame, frame.f_lineno)
            elif event == "return":
                self.on_exit_frame(watches, frame)
            return local

        def global_trace(frame, event, arg):
            if event == "call" and self.watches_for_code(frame.f_code) is not None:
                self.monitor.prepare()
                return local
            return None

        threading.settrace(global_trace)
        sys.settrace(global_trace)
        frame = sys._getframe(1)
        while frame is not None:
            if self.watches_for_code(frame.f_code) is not None:
                frame.f_trace = local
            frame = frame.f_back


def _is_ancestor(candidate: Any, frame: Any) -> bool:
    f = frame.f_back
    while f is not None:
        if f is candidate:
            return True
        f = f.f_back
    return False


_active: Optional[Tuple[Tracer, Monitor]] = None


def install(
    watches: List[Watch],
    interval: float = 0.1,
    backend: Optional[str] = None,
    open_window: Optional[bool] = None,
) -> Optional[Tracer]:
    """Start watching ``watches`` in this process. Safe to call once per process."""
    global _active
    if _active is not None or not watches:
        return _active[0] if _active else None

    def first_session(watch: Watch) -> None:
        want = watch.open_window if open_window is None else open_window
        if want:
            from .terminal import ensure_viewer

            ensure_viewer()

    monitor = Monitor(watches, interval=interval, on_first_session=first_session)
    tracer = Tracer(watches, monitor)
    tracer.start(backend)
    _active = (tracer, monitor)
    return tracer


def uninstall() -> None:
    global _active
    if _active is None:
        return
    tracer, monitor = _active
    tracer.stop()
    monitor.close()
    _active = None
