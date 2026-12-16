"""The live viewer that runs in its own terminal window (``linewatch view``)."""

from __future__ import annotations

import atexit
import json
import os
import sys
import time
from collections import deque
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

from .registry import ensure_home, events_path, load_watches, spawn_lock_path, viewer_pid_path

SPARK = "▁▂▃▄▅▆▇█"


def fmt_bytes(n: Optional[float], signed: bool = False) -> str:
    if n is None:
        return "-"
    sign = ""
    if signed:
        sign = "+" if n >= 0 else "-"
        n = abs(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{sign}{n:.0f} {unit}" if unit == "B" else f"{sign}{n:.1f} {unit}"
        n /= 1024
    return f"{sign}{n:.1f} TB"


def fmt_seconds(s: Optional[float]) -> str:
    if s is None:
        return "-"
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 120:
        return f"{s:.2f} s"
    m, sec = divmod(s, 60)
    return f"{int(m)}m {sec:02.0f}s"


def fmt_cpu(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.1f}%"


def sparkline(values: List[float], width: int = 24) -> str:
    vals = list(values)[-width:]
    if not vals:
        return ""
    hi = max(vals) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int(v / hi * (len(SPARK) - 1)))] for v in vals)


def fmt_gpu(sample: Dict[str, Any]) -> str:
    parts = []
    for gpu in sample.get("gpu", []) or []:
        bits = [f"gpu{gpu.get('index', 0)}"]
        if gpu.get("util") is not None:
            bits.append(f"{gpu['util']}%")
        if gpu.get("proc_mem") is not None:
            bits.append(fmt_bytes(gpu["proc_mem"]))
        elif gpu.get("mem_used") is not None:
            bits.append(f"dev {fmt_bytes(gpu['mem_used'])}")
        parts.append(" ".join(bits))
    torch_mem = sample.get("torch_cuda")
    if torch_mem:
        parts.append(f"torch {fmt_bytes(torch_mem.get('allocated'))}")
    return ", ".join(parts) if parts else "-"


class Row:
    def __init__(self, event: Dict[str, Any]) -> None:
        self.pid = event.get("pid")
        self.watch = event.get("watch")
        self.where = event.get("where", "?")
        self.session = event.get("session")
        self.status = "inside"
        self.entries = 1
        self.elapsed = 0.0
        self.sample: Dict[str, Any] = event.get("sample") or {}
        self.rss_start = self.sample.get("rss")
        self.cpu_hist: Deque[float] = deque(maxlen=60)
        self.rss_hist: Deque[float] = deque(maxlen=60)
        self.summary: Optional[Dict[str, Any]] = None
        self.updated = time.time()

    def update(self, event: Dict[str, Any]) -> None:
        self.updated = time.time()
        if event.get("session") != self.session:
            self.__init__(event)  # type: ignore[misc]
        sample = event.get("sample") or {}
        if sample:
            self.sample = sample
            if sample.get("cpu") is not None:
                self.cpu_hist.append(float(sample["cpu"]))
            self.rss_hist.append(float(sample.get("rss", 0)))
        if event["type"] == "sample":
            self.status = "inside"
            self.elapsed = event.get("elapsed", self.elapsed)
            self.entries = event.get("entries", self.entries)
        elif event["type"] == "end":
            self.status = "exited" if event.get("exiting") else "done"
            self.summary = event.get("summary") or {}
            self.elapsed = self.summary.get("duration", self.elapsed)
            self.entries = self.summary.get("entries", self.entries)


class ViewerState:
    def __init__(self, history: int = 15) -> None:
        self.rows: Dict[Tuple[Any, Any], Row] = {}
        self.finished: Deque[Dict[str, Any]] = deque(maxlen=history)
        self.errors: Deque[str] = deque(maxlen=3)
        self.events_seen = 0

    def apply(self, event: Dict[str, Any]) -> None:
        self.events_seen += 1
        kind = event.get("type")
        if kind == "error":
            self.errors.append(f"pid {event.get('pid')}: {event.get('message')}")
            return
        key = (event.get("pid"), event.get("watch"))
        if kind == "start" or key not in self.rows:
            self.rows[key] = Row(event)
        row = self.rows[key]
        row.update(event)
        if kind == "end":
            self.finished.appendleft(event)


def describe_event(event: Dict[str, Any]) -> str:
    """One-line text form of an event (used by ``--plain``)."""
    kind = event.get("type")
    where = event.get("where", "?")
    head = f"[pid {event.get('pid')}] {where} #{event.get('session')}"
    sample = event.get("sample") or {}
    if kind == "start":
        return f"{head} ENTER  rss {fmt_bytes(sample.get('rss'))}"
    if kind == "sample":
        return (
            f"{head} {fmt_seconds(event.get('elapsed')):>9}  cpu {fmt_cpu(sample.get('cpu')):>7}  "
            f"rss {fmt_bytes(sample.get('rss'))}  gpu {fmt_gpu(sample)}"
        )
    if kind == "end":
        s = event.get("summary") or {}
        cpu = s.get("cpu_avg")
        cpu_text = f"{cpu:.1f}%" if cpu is not None else "-"
        extra = " (program exited inside the lines)" if event.get("exiting") else ""
        gpu = f"  gpu peak {fmt_bytes(s.get('gpu_mem_peak'))}" if s.get("gpu_mem_peak") is not None else ""
        return (
            f"{head} LEAVE  {fmt_seconds(s.get('duration'))}  x{s.get('entries')}  cpu avg {cpu_text}  "
            f"rss peak {fmt_bytes(s.get('rss_peak'))} ({fmt_bytes(s.get('rss_delta'), signed=True)}){gpu}{extra}"
        )
    if kind == "error":
        return f"[pid {event.get('pid')}] error: {event.get('message')}"
    return json.dumps(event)


RECENT_BYTES = 256 * 1024


def follow(
    path: str,
    from_start: bool = False,
    poll: float = 0.1,
    stop_after: Optional[float] = None,
    recent: bool = False,
) -> Iterator[Optional[Dict[str, Any]]]:
    """Yield events appended to ``path``; yields None when idle so callers can redraw.

    With ``recent`` the last part of the file is read too, so that a viewer
    opened by a script that is already inside the watched lines does not miss
    the start of the session.
    """
    ensure_home()
    fh = None
    pos = 0
    inode = None
    started = time.time()
    buf = ""
    if not os.path.exists(path):
        from_start = True  # everything written from now on is new
    while True:
        if stop_after is not None and time.time() - started > stop_after:
            return
        if fh is None:
            try:
                fh = open(path, "r", encoding="utf-8", errors="replace")
                st = os.fstat(fh.fileno())
                inode = st.st_ino
                if not from_start and pos == 0:
                    size = fh.seek(0, os.SEEK_END)
                    if recent and size:
                        fh.seek(max(0, size - RECENT_BYTES))
                        if fh.tell():
                            fh.readline()  # drop the partial first line
                pos = fh.tell()
            except OSError:
                fh = None
                yield None
                time.sleep(poll)
                continue
        chunk = fh.read()
        if chunk:
            buf += chunk
            pos = fh.tell()
            *lines, buf = buf.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
            continue
        # Handle truncation / replacement (``linewatch clear --events``).
        try:
            st = os.stat(path)
            if st.st_ino != inode or st.st_size < pos:
                fh.close()
                fh, pos, buf = None, 0, ""
                from_start = True
                continue
        except OSError:
            pass
        yield None
        time.sleep(poll)


def _claim_pidfile() -> None:
    ensure_home()
    path = viewer_pid_path()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))
    try:
        os.unlink(spawn_lock_path())
    except OSError:
        pass

    def release() -> None:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                if fh.read().strip() == str(os.getpid()):
                    os.unlink(path)
        except OSError:
            pass

    atexit.register(release)


def _render(state: ViewerState, width: int = 160) -> Any:
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    watches = load_watches()
    header = Text()
    header.append("linewatch", style="bold cyan")
    header.append(f"  watching {len(watches)} range(s): ", style="dim")
    header.append(", ".join(f"{w.describe()} [{w.id}]" for w in watches) or "none (add one with `linewatch watch`)")

    # On narrow terminals drop the less important columns instead of wrapping.
    wide = width >= 120
    live_cols = ["Lines", "PID", "Status", "Time in range", "Hits", "CPU", "CPU trend", "RSS", "RSS Δ", "GPU"]
    if not wide:
        live_cols = ["Lines", "Status", "Time", "CPU", "RSS", "RSS Δ", "GPU"]
    live = Table(expand=True, title="Live", title_justify="left", title_style="bold")
    for col in live_cols:
        live.add_column(col, justify="left" if col in ("Lines", "Status", "CPU trend", "GPU") else "right",
                        no_wrap=col in ("Lines", "Status", "Time", "Time in range"))
    now = time.time()
    rows = sorted(state.rows.values(), key=lambda r: -r.updated)[:12]
    for row in rows:
        if row.status != "inside" and now - row.updated > 30:
            continue
        sample = row.sample
        status_style = {"inside": "bold green", "done": "dim", "exited": "yellow"}.get(row.status, "")
        rss = sample.get("rss")
        delta = (rss - row.rss_start) if (rss is not None and row.rss_start is not None) else None
        cells = {
            "Lines": row.where,
            "PID": str(row.pid),
            "Status": Text(f"{row.status} #{row.session}", style=status_style),
            "Time in range": fmt_seconds(row.elapsed),
            "Time": fmt_seconds(row.elapsed),
            "Hits": str(row.entries),
            "CPU": fmt_cpu(sample.get("cpu")),
            "CPU trend": Text(sparkline(list(row.cpu_hist)), style="cyan"),
            "RSS": fmt_bytes(rss),
            "RSS Δ": fmt_bytes(delta, signed=True),
            "GPU": fmt_gpu(sample),
        }
        live.add_row(*[cells[c] for c in live_cols])
    if not live.row_count:
        live.add_row("[dim]waiting for a watched line to run…[/dim]", *[""] * (len(live_cols) - 1))

    done_cols = ["Lines", "PID", "#", "Duration", "Hits", "CPU avg", "CPU peak", "RSS peak", "RSS Δ", "GPU mem peak"]
    if not wide:
        done_cols = ["Lines", "Duration", "CPU avg", "RSS peak", "RSS Δ", "GPU peak"]
    done = Table(expand=True, title="Finished sessions", title_justify="left", title_style="bold")
    for col in done_cols:
        done.add_column(col, justify="left" if col == "Lines" else "right", no_wrap=col in ("Lines", "Duration"))
    for event in state.finished:
        s = event.get("summary") or {}
        cpu_avg = s.get("cpu_avg")
        cpu_peak = s.get("cpu_peak")
        cells = {
            "Lines": event.get("where", "?"),
            "PID": str(event.get("pid")),
            "#": str(event.get("session")),
            "Duration": fmt_seconds(s.get("duration")),
            "Hits": str(s.get("entries")),
            "CPU avg": fmt_cpu(cpu_avg),
            "CPU peak": fmt_cpu(cpu_peak),
            "RSS peak": fmt_bytes(s.get("rss_peak")),
            "RSS Δ": fmt_bytes(s.get("rss_delta"), signed=True),
            "GPU mem peak": fmt_bytes(s.get("gpu_mem_peak")),
            "GPU peak": fmt_bytes(s.get("gpu_mem_peak")),
        }
        done.add_row(*[cells[c] for c in done_cols])

    parts: List[Any] = [header, live, done]
    if state.errors:
        parts.append(Text("\n".join(state.errors), style="red"))
    parts.append(Text("CPU is % of one core (like top). Ctrl+C to close.", style="dim"))
    return Panel(Group(*parts), border_style="cyan")


RECENT_SECONDS = 15.0


def run_viewer(plain: bool = False, from_start: bool = False, stop_after: Optional[float] = None) -> int:
    import signal

    _claim_pidfile()
    if hasattr(signal, "SIGTERM"):
        # Turn "window closed" / kill into a normal exit so the pid file is removed.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
    path = events_path()
    opened = time.time()

    def events() -> Iterator[Optional[Dict[str, Any]]]:
        for event in follow(path, from_start=from_start, stop_after=stop_after, recent=True):
            if event is not None and not from_start and event.get("t", opened) < opened - RECENT_SECONDS:
                continue  # older history; use --all to replay it
            yield event

    try:
        if plain:
            print(f"linewatch viewer: following {path}", flush=True)
            for event in events():
                if event is not None:
                    print(describe_event(event), flush=True)
            return 0

        from rich.console import Console
        from rich.live import Live

        state = ViewerState()
        console = Console()
        console.set_window_title("linewatch")
        with Live(_render(state, console.width), console=console, refresh_per_second=8, screen=False) as live:
            last = 0.0
            for event in events():
                if event is not None:
                    state.apply(event)
                now = time.time()
                if event is None or now - last > 0.12:
                    live.update(_render(state, console.width))
                    last = now
        return 0
    except KeyboardInterrupt:
        return 0
