"""Command-line interface: ``linewatch watch 10 20 train.py`` and friends."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, List, Optional, Sequence, Set

from . import __version__
from .registry import (
    Watch,
    add_watch,
    clear_watches,
    events_path,
    load_watches,
    normalize_file,
    remove_watch,
)


def executable_lines(path: str) -> Set[int]:
    """Line numbers in ``path`` that hold code Python can run."""
    with open(path, "rb") as fh:
        source = fh.read()
    code = compile(source, path, "exec", dont_inherit=True)
    lines: Set[int] = set()
    stack = [code]
    while stack:
        co = stack.pop()
        for _, _, line in co.co_lines():
            if line is not None:
                lines.add(line)
        stack.extend(c for c in co.co_consts if hasattr(c, "co_code"))
    return lines


def _parse_watch_args(args: Sequence[str]) -> tuple:
    """Accept ``FROM TO FILE`` (the documented order) or ``FILE FROM TO``."""
    if len(args) != 3:
        raise SystemExit("usage: linewatch watch FROM_LINE TO_LINE FILE")
    a, b, c = args
    try:
        return int(a), int(b), c
    except ValueError:
        pass
    try:
        return int(b), int(c), a
    except ValueError:
        raise SystemExit("usage: linewatch watch FROM_LINE TO_LINE FILE (line numbers must be integers)")


def _validate(path: str, start: int, end: int) -> List[str]:
    warnings = []
    if not os.path.isfile(path):
        raise SystemExit(f"error: no such file: {path}")
    if start < 1 or end < start:
        raise SystemExit("error: lines must satisfy 1 <= FROM_LINE <= TO_LINE")
    with open(path, "rb") as fh:
        total = fh.read().count(b"\n") + 1
    if start > total:
        raise SystemExit(f"error: {path} has only {total} lines")
    if not path.endswith((".py", ".pyw")):
        warnings.append("this does not look like a Python file; only Python code can be watched")
        return warnings
    try:
        lines = executable_lines(path)
    except SyntaxError as exc:
        warnings.append(f"could not parse the file ({exc.msg} on line {exc.lineno}); watching anyway")
        return warnings
    if not any(start <= n <= end for n in lines):
        warnings.append(
            f"lines {start}-{end} contain no executable code (only comments, blank lines or "
            "docstrings?), so nothing will be measured"
        )
    return warnings


def cmd_watch(ns: argparse.Namespace) -> int:
    from .hook import install_hook
    from .terminal import ensure_viewer, viewer_running

    start, end, file = _parse_watch_args(ns.spec)
    for w in _validate(file, start, end):
        print(f"warning: {w}", file=sys.stderr)
    watch = add_watch(file, start, end, label=ns.label or "", open_window=not ns.no_window)
    hook = install_hook()
    print(f"Watching {watch.describe()}  [id {watch.id}]")
    print(f"  file: {watch.file}")
    if hook:
        print(f"  start-up hook: {hook}")
        print(f"  Now run your script as usual with this Python ({sys.executable}).")
    else:
        print("  Could not install the start-up hook (site-packages is not writable).")
        print(f"  Run your script with:  linewatch run {file}")
    if ns.here:
        print("Showing live usage here. Run your script in another terminal. Ctrl+C to stop viewing.")
        from .viewer import run_viewer

        return run_viewer(plain=ns.plain)
    if ns.no_window:
        print("  No window will open; run `linewatch view` in another terminal to see results.")
    elif viewer_running():
        print("  A viewer window is already open.")
    elif ensure_viewer(wait=2.0):
        print("  Opened the live viewer in a new terminal window.")
    else:
        print("  Could not open a new terminal window here (no desktop session?).")
        print("  Run `linewatch view` in another terminal to see live results.")
    return 0


def cmd_list(ns: argparse.Namespace) -> int:
    from .hook import installed_path

    watches = load_watches()
    if not watches:
        print("No watches. Add one with: linewatch watch FROM_LINE TO_LINE FILE")
        return 0
    for w in watches:
        print(f"{w.id}  {w.file}:{w.start}-{w.end}" + (f"  ({w.label})" if w.label else ""))
    if not installed_path():
        print("\nnote: the start-up hook is not installed; run `linewatch hook install` or use `linewatch run`.")
    return 0


def cmd_remove(ns: argparse.Namespace) -> int:
    status = 0
    for watch_id in ns.ids:
        removed = remove_watch(watch_id)
        if removed:
            print(f"Removed {removed.describe()} [{removed.id}]")
        else:
            print(f"No watch with id {watch_id}", file=sys.stderr)
            status = 1
    return status


def cmd_clear(ns: argparse.Namespace) -> int:
    count = clear_watches()
    print(f"Removed {count} watch(es).")
    if ns.events:
        try:
            os.unlink(events_path())
            print("Deleted the event log.")
        except OSError:
            pass
    if ns.unhook:
        from .hook import uninstall_hook

        for path in uninstall_hook():
            print(f"Removed start-up hook {path}")
    return 0


def cmd_view(ns: argparse.Namespace) -> int:
    from .viewer import run_viewer

    return run_viewer(plain=ns.plain, from_start=ns.all)


def cmd_run(ns: argparse.Namespace) -> int:
    import runpy

    from .tracer import install, uninstall

    if not ns.script:
        raise SystemExit("usage: linewatch run [-l FROM TO] script.py [args...]")
    script = ns.script[0]
    if not os.path.isfile(script):
        raise SystemExit(f"error: no such file: {script}")
    target = normalize_file(script)
    watches: List[Watch] = [w for w in load_watches()]
    for start, end in ns.lines or []:
        for w in _validate(script, start, end):
            print(f"warning: {w}", file=sys.stderr)
        watches.append(Watch(file=target, start=start, end=end, open_window=not ns.no_window))
    if not any(w.file == target for w in watches):
        print(f"warning: no watched lines in {script}; add some with -l FROM TO", file=sys.stderr)
    if ns.no_window:
        os.environ["LINEWATCH_NO_WINDOW"] = "1"
    # The start-up hook may already be watching the registered ranges in this
    # process; replace it so the -l ranges are included.
    uninstall()
    install(watches, interval=ns.interval, backend=ns.backend)
    sys.argv = list(ns.script)
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    finally:
        uninstall()
    return 0


def cmd_hook(ns: argparse.Namespace) -> int:
    from .hook import install_hook, installed_path, uninstall_hook

    if ns.action == "install":
        path = install_hook()
        print(f"Installed: {path}" if path else "Could not write to site-packages.")
        return 0 if path else 1
    if ns.action == "uninstall":
        removed = uninstall_hook()
        print("\n".join(f"Removed {p}" for p in removed) or "No hook was installed.")
        return 0
    path = installed_path()
    print(f"Installed at {path}" if path else "Not installed.")
    return 0


def cmd_doctor(ns: argparse.Namespace) -> int:
    from .hook import installed_path
    from .metrics import GpuReader
    from .registry import home
    from .terminal import _linux_terminal, viewer_command, viewer_running

    print(f"linewatch {__version__} on Python {sys.version.split()[0]} ({sys.executable})")
    print(f"tracing backend: {'sys.monitoring (low overhead)' if hasattr(sys, 'monitoring') else 'sys.settrace (slower)'}")
    print(f"data directory: {home()}")
    print(f"start-up hook: {installed_path() or 'not installed'}")
    print(f"watches: {len(load_watches())}")
    gpu = GpuReader()
    print(f"GPU: {'NVIDIA via NVML, ' + str(len(gpu.read(os.getpid()))) + ' device(s)' if gpu.available else gpu.error}")
    if sys.platform.startswith("linux"):
        launcher = _linux_terminal(viewer_command())
        print(f"new terminal window: {launcher[0] if launcher else 'unavailable (no DISPLAY or no known terminal)'}")
    else:
        print(f"new terminal window: {'Windows console' if sys.platform == 'win32' else 'macOS Terminal.app'}")
    print(f"viewer running: {'yes' if viewer_running() else 'no'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="linewatch",
        description="Measure CPU, memory and GPU usage while specific lines of a Python file run.",
    )
    p.add_argument("--version", action="version", version=f"linewatch {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    w = sub.add_parser("watch", help="watch a line range: linewatch watch FROM_LINE TO_LINE FILE")
    w.add_argument("spec", nargs=3, metavar="ARG", help="FROM_LINE TO_LINE FILE")
    w.add_argument("--label", help="a name to show in the viewer")
    w.add_argument("--no-window", action="store_true", help="never open a viewer window automatically")
    w.add_argument("--here", action="store_true", help="show the live viewer in this terminal instead")
    w.add_argument("--plain", action="store_true", help="with --here: print plain lines instead of a dashboard")
    w.set_defaults(func=cmd_watch)

    sub.add_parser("list", help="list watched ranges").set_defaults(func=cmd_list)

    r = sub.add_parser("remove", help="stop watching a range")
    r.add_argument("ids", nargs="+")
    r.set_defaults(func=cmd_remove)

    c = sub.add_parser("clear", help="remove all watches")
    c.add_argument("--events", action="store_true", help="also delete the event log")
    c.add_argument("--unhook", action="store_true", help="also remove the start-up hook")
    c.set_defaults(func=cmd_clear)

    v = sub.add_parser("view", help="open the live viewer in this terminal")
    v.add_argument("--plain", action="store_true", help="print one line per event instead of a dashboard")
    v.add_argument("--all", action="store_true", help="replay earlier events too")
    v.set_defaults(func=cmd_view)

    rn = sub.add_parser("run", help="run a script with watching on, without the start-up hook")
    rn.add_argument("-l", "--lines", nargs=2, type=int, action="append", metavar=("FROM", "TO"))
    rn.add_argument("--interval", type=float, default=0.1, help="seconds between samples (default 0.1)")
    rn.add_argument("--backend", choices=["monitoring", "settrace"], help=argparse.SUPPRESS)
    rn.add_argument("--no-window", action="store_true")
    rn.add_argument("script", nargs=argparse.REMAINDER)
    rn.set_defaults(func=cmd_run)

    h = sub.add_parser("hook", help="install, remove or check the start-up hook")
    h.add_argument("action", choices=["install", "uninstall", "status"])
    h.set_defaults(func=cmd_hook)

    sub.add_parser("doctor", help="check what works on this machine").set_defaults(func=cmd_doctor)
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return int(ns.func(ns) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
