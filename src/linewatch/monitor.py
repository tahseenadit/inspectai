"""Turns enter/leave signals from the tracer into sampled sessions.

The tracer only flips cheap flags (``enter`` / ``leave``). A background thread
does all the expensive work: reading CPU, memory and GPU usage, deciding when a
session has ended, and writing events for the viewer.

A *session* starts when execution enters the watched lines and ends when it has
stayed outside them for longer than ``grace`` seconds. Re-entering within the
grace period (for example on every iteration of a loop) continues the same
session and only bumps its ``entries`` counter.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from .registry import Watch, ensure_home, events_path


class EventWriter:
    """Appends one JSON object per line to the shared events file."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or events_path()
        self._lock = threading.Lock()

    def write(self, event: Dict[str, Any]) -> None:
        line = json.dumps(event, separators=(",", ":")) + "\n"
        data = line.encode("utf-8")
        with self._lock:
            try:
                ensure_home()
                # O_APPEND keeps whole lines intact when several processes write at once.
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
            except OSError:
                pass


class _Session:
    def __init__(self, number: int, start: float) -> None:
        self.number = number
        self.start = start
        self.entries = 1
        self.samples = 0
        self.cpu_total = 0.0
        self.cpu_peak = 0.0
        self.rss_start: Optional[int] = None
        self.rss_peak = 0
        self.rss_last = 0
        self.gpu_mem_peak: Optional[int] = None
        self.gpu_util_peak: Optional[float] = None
        self.started_event_sent = False
        self.first_cpu: Optional[tuple] = None  # (t, cpu_time) of the first sample
        self.last_cpu: Optional[tuple] = None

    def add(self, sample: Dict[str, Any]) -> None:
        if sample.get("cpu_time") is not None and sample.get("t") is not None:
            point = (sample["t"], sample["cpu_time"])
            if self.first_cpu is None:
                self.first_cpu = point
            self.last_cpu = point
        cpu = sample.get("cpu")
        if cpu is not None:
            self.samples += 1
            self.cpu_total += cpu
            self.cpu_peak = max(self.cpu_peak, cpu)
        rss = int(sample.get("rss", 0))
        if self.rss_start is None:
            self.rss_start = rss
        self.rss_peak = max(self.rss_peak, rss)
        self.rss_last = rss
        for gpu in sample.get("gpu", []) or []:
            mem = gpu.get("proc_mem")
            if mem is not None:
                self.gpu_mem_peak = max(self.gpu_mem_peak or 0, mem)
            util = gpu.get("util")
            if util is not None:
                self.gpu_util_peak = max(self.gpu_util_peak or 0, util)

    def _cpu_avg(self) -> Optional[float]:
        # Prefer CPU seconds over wall seconds across the session: unlike an
        # average of samples it does not depend on how evenly samples were spaced.
        if self.first_cpu and self.last_cpu and self.last_cpu[0] - self.first_cpu[0] > 0.05:
            (t0, c0), (t1, c1) = self.first_cpu, self.last_cpu
            return round(max(0.0, (c1 - c0) / (t1 - t0) * 100.0), 1)
        return round(self.cpu_total / self.samples, 1) if self.samples else None

    def summary(self, end: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "duration": max(0.0, end - self.start),
            "entries": self.entries,
            "samples": self.samples,
            "cpu_avg": self._cpu_avg(),
            "cpu_peak": self.cpu_peak if self.samples else None,
            "rss_start": self.rss_start,
            "rss_peak": self.rss_peak or None,
            "rss_end": self.rss_last or None,
        }
        if self.rss_start is not None and self.rss_last:
            out["rss_delta"] = self.rss_last - self.rss_start
        if self.gpu_mem_peak is not None:
            out["gpu_mem_peak"] = self.gpu_mem_peak
        if self.gpu_util_peak is not None:
            out["gpu_util_peak"] = self.gpu_util_peak
        return out


class WatchState:
    """Per-watch bookkeeping shared between the tracer and the sampler thread."""

    def __init__(self, watch: Watch) -> None:
        self.watch = watch
        # thread id -> frame that entered the range (used to tell callees from exits)
        self.inside: Dict[int, Any] = {}
        self.last_leave = 0.0
        self.session: Optional[_Session] = None
        self.session_count = 0


class Monitor:
    def __init__(
        self,
        watches: List[Watch],
        interval: float = 0.1,
        grace: Optional[float] = None,
        writer: Optional[EventWriter] = None,
        reader_factory: Optional[Callable[[], Any]] = None,
        on_first_session: Optional[Callable[[Watch], None]] = None,
    ) -> None:
        self.states = {w.id: WatchState(w) for w in watches}
        self.interval = interval
        self.grace = interval if grace is None else grace
        self.writer = writer or EventWriter()
        self._reader_factory = reader_factory
        self._reader: Any = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._on_first_session = on_first_session
        self._first_session_seen = False
        self.pid = os.getpid()
        # Called after the sampler notices a frame was unwound by an exception.
        self.on_forced_leave: Optional[Callable[[], None]] = None

    # ----- called from the tracer (must stay cheap) -----

    def enter(self, watch_id: str, frame: Any) -> None:
        state = self.states[watch_id]
        tid = threading.get_ident()
        with self._lock:
            if tid in state.inside:
                return
            state.inside[tid] = frame
            if state.session is None:
                state.session_count += 1
                state.session = _Session(state.session_count, time.perf_counter())
                self._ensure_thread()
                self._wake.set()
            else:
                state.session.entries += 1

    def leave(self, watch_id: str) -> None:
        state = self.states[watch_id]
        tid = threading.get_ident()
        with self._lock:
            if state.inside.pop(tid, None) is not None and not state.inside:
                state.last_leave = time.perf_counter()

    def entered_frame(self, watch_id: str) -> Any:
        return self.states[watch_id].inside.get(threading.get_ident())

    # ----- sampler thread -----

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        # Fork safety: a forked child inherits our state but not our thread.
        if self.pid != os.getpid():
            self.pid = os.getpid()
            self._reader = None
        self._thread = threading.Thread(target=self._run, name="linewatch-sampler", daemon=True)
        self._thread.start()
        if not getattr(self, "_atexit_registered", False):
            atexit.register(self.close)
            self._atexit_registered = True

    def _get_reader(self) -> Any:
        if self._reader is None:
            if self._reader_factory is not None:
                self._reader = self._reader_factory()
            else:
                from .metrics import MetricsReader

                self._reader = MetricsReader()
        return self._reader

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.interval)
            self._wake.clear()
            try:
                self.tick()
            except Exception as exc:  # never let the monitor crash the user's program
                self._emit("error", None, {"message": repr(exc)})
                time.sleep(self.interval)

    def prepare(self) -> None:
        """Create the metrics reader now, so the first sample is not delayed.

        Called by the tracer the first time it sees code from a watched file,
        which keeps start-up cost at zero for processes that never run it.
        """
        try:
            self._get_reader()
        except Exception:
            pass

    def _base(self, kind: str, state: Optional[WatchState], session: Optional[int] = None) -> Dict[str, Any]:
        event: Dict[str, Any] = {"type": kind, "t": time.time(), "pid": self.pid}
        if state is not None:
            event.update(
                watch=state.watch.id,
                where=state.watch.describe(),
                file=state.watch.file,
                start=state.watch.start,
                end=state.watch.end,
                session=session if session is not None else (state.session.number if state.session else None),
            )
        return event

    def _emit(self, kind: str, state: Optional[WatchState], extra: Dict[str, Any], session: Optional[int] = None) -> None:
        event = self._base(kind, state, session)
        event.update(extra)
        self.writer.write(event)

    def _drop_finished_frames(self, state: WatchState) -> None:
        """Forget entries whose frame is no longer running (exceptions, finished threads)."""
        if not state.inside:
            return
        current = sys._current_frames()
        for tid, frame in list(state.inside.items()):
            top = current.get(tid)
            alive = False
            while top is not None:
                if top is frame:
                    alive = True
                    break
                top = top.f_back
            if not alive:
                with self._lock:
                    if state.inside.pop(tid, None) is not None and not state.inside:
                        state.last_leave = time.perf_counter()
                if self.on_forced_leave is not None:
                    self.on_forced_leave()

    def tick(self, final: bool = False) -> None:
        active = [s for s in self.states.values() if s.session is not None]
        if not active:
            return
        sample = self._get_reader().read()
        now = time.perf_counter()
        for state in active:
            session = state.session
            assert session is not None
            if not final:
                self._drop_finished_frames(state)
            if not session.started_event_sent:
                session.started_event_sent = True
                if not self._first_session_seen:
                    self._first_session_seen = True
                    if self._on_first_session is not None:
                        try:
                            self._on_first_session(state.watch)
                        except Exception:
                            pass
                self._emit("start", state, {"sample": sample, "argv": sys.argv[:8]})
            session.add(sample)
            still_inside = bool(state.inside) and not final
            if still_inside or (not final and now - state.last_leave < self.grace):
                self._emit("sample", state, {"sample": sample, "elapsed": now - session.start, "entries": session.entries})
                continue
            with self._lock:
                if state.inside and not final:
                    # Re-entered between our check and now: the session goes on.
                    continue
                was_inside = bool(state.inside)
                state.session = None
                state.inside.clear()
            if was_inside or state.last_leave < session.start:
                end = now  # program exited while still inside the lines
            else:
                end = state.last_leave
            self._emit("end", state, {"summary": session.summary(end), "sample": sample, "exiting": final}, session.number)

    def close(self) -> None:
        """Flush open sessions, e.g. when the program exits inside the watched lines."""
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2 * self.interval + 1)
        try:
            self.tick(final=True)
        except Exception:
            pass
