"""Command-line interface: ``inspectai watch 10 20 train.py`` and friends."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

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
        raise SystemExit("usage: inspectai watch FROM_LINE TO_LINE FILE")
    a, b, c = args
    try:
        return int(a), int(b), c
    except ValueError:
        pass
    try:
        return int(b), int(c), a
    except ValueError:
        raise SystemExit("usage: inspectai watch FROM_LINE TO_LINE FILE (line numbers must be integers)")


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
        print(f"  Run your script with:  inspectai run {file}")
    if ns.here:
        print("Showing live usage here. Run your script in another terminal. Ctrl+C to stop viewing.")
        from .viewer import run_viewer

        return run_viewer(plain=ns.plain)
    if ns.no_window:
        print("  No window will open; run `inspectai view` in another terminal to see results.")
    elif viewer_running():
        print("  A viewer window is already open.")
    elif ensure_viewer(wait=2.0):
        print("  Opened the live viewer in a new terminal window.")
    else:
        print("  Could not open a new terminal window here (no desktop session?).")
        print("  Run `inspectai view` in another terminal to see live results.")
    return 0


def cmd_list(ns: argparse.Namespace) -> int:
    from .hook import installed_path

    watches = load_watches()
    if not watches:
        print("No watches. Add one with: inspectai watch FROM_LINE TO_LINE FILE")
        return 0
    for w in watches:
        print(f"{w.id}  {w.file}:{w.start}-{w.end}" + (f"  ({w.label})" if w.label else ""))
    if not installed_path():
        print("\nnote: the start-up hook is not installed; run `inspectai hook install` or use `inspectai run`.")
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
        raise SystemExit("usage: inspectai run [-l FROM TO] script.py [args...]")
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
        os.environ["INSPECTAI_NO_WINDOW"] = "1"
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

    print(f"inspectai {__version__} on Python {sys.version.split()[0]} ({sys.executable})")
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


def _print_run(path: Any, ns: argparse.Namespace) -> None:
    from .lineage import Run, build_tree, timeline_lines

    run = Run(path) if isinstance(path, str) else path
    if getattr(ns, "json", False):
        import json

        print(json.dumps({"run": run.id, "info": run.info, "calls": [c.to_dict() for c in run.roots]}, indent=2))
        return
    if getattr(ns, "timeline", False):
        print("\n".join(timeline_lines(run)) or "no agent calls recorded")
        return
    from rich.console import Console

    Console().print(build_tree(run, full=getattr(ns, "full", False), width=getattr(ns, "width", 70)))


def cmd_lineage_run(ns: argparse.Namespace) -> int:
    import runpy

    from .lineage import DEFAULT_PATTERNS, Recorder, active
    from .terminal import open_in_new_terminal

    if not ns.script:
        raise SystemExit("usage: inspectai lineage run [-a PATTERN]... script.py [args...]")
    script = ns.script[0]
    if not os.path.isfile(script):
        raise SystemExit(f"error: no such file: {script}")
    existing = active()
    if existing is not None:  # the start-up hook started one; ours replaces it
        existing.stop()
    patterns = (ns.agents or []) + ([] if ns.no_defaults else DEFAULT_PATTERNS)
    rec = Recorder(patterns, max_len=ns.max_len)
    if ns.window:
        if open_in_new_terminal([sys.executable, "-m", "inspectai", "lineage", "show", rec.run_id, "--follow"]):
            import time

            time.sleep(1.0)  # give the window a moment to start
        else:
            print("inspectai: could not open a new terminal window", file=sys.stderr)
    rec.start()
    sys.argv = list(ns.script)
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    code = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        rec.stop()
    if not os.path.exists(rec.path):
        print(f"\ninspectai: no agent calls matched {patterns}. Add patterns with -a, e.g. -a '*Planner.plan'.",
              file=sys.stderr)
        return code
    if not ns.quiet:
        print(file=sys.stderr)
        _print_run(rec.path, ns)
    print(f"\nrun id: {rec.run_id}   (inspectai lineage show {rec.run_id})", file=sys.stderr)
    return code


def _follow_trace(trace_id: str, ns: argparse.Namespace) -> int:
    import time

    from rich.console import Console
    from rich.live import Live

    from .lineage import Trace, build_tree

    console = Console()
    console.set_window_title(f"inspectai trace {trace_id}")
    trace = Trace(trace_id)
    try:
        with Live(build_tree(trace, full=ns.full, width=ns.width), console=console, refresh_per_second=8) as live:
            while True:
                if trace.refresh():
                    live.update(build_tree(trace, full=ns.full, width=ns.width))
                time.sleep(0.15)
    except KeyboardInterrupt:
        return 0


def cmd_lineage_show(ns: argparse.Namespace) -> int:
    from .lineage import Run, Trace, build_tree, find_run, runs_dir

    if ns.trace:
        if ns.follow:
            return _follow_trace(ns.trace, ns)
        from .lineage import payload_view

        carried_path = os.path.join(runs_dir(), f"{ns.trace}.carried.json")
        if os.path.exists(carried_path) and not ns.follow:
            import json

            from .carry import Payload

            with open(carried_path, encoding="utf-8") as fh:
                _print_run(payload_view(Payload.from_dict(json.load(fh))), ns)
            return 0
        trace = Trace(ns.trace)
        if not trace.calls:
            print(f"No calls recorded for trace {ns.trace}.", file=sys.stderr)
            return 1
        _print_run(trace, ns)
        return 0
    if ns.follow:
        import time

        from rich.console import Console
        from rich.live import Live

        console = Console()
        console.set_window_title("inspectai lineage")
        path = find_run(ns.run) if ns.run != "latest" else None
        target = ns.run if ns.run != "latest" else None
        try:
            run = None
            with Live(console=console, refresh_per_second=8) as live:
                while True:
                    if run is None:
                        candidate = find_run(target) if target else (path or find_run("latest"))
                        if candidate is None and target:
                            candidate_path = os.path.join(runs_dir(), f"{target}.jsonl")
                            candidate = candidate_path if os.path.exists(candidate_path) else None
                        if candidate:
                            run = Run(candidate)
                            live.update(build_tree(run, full=ns.full, width=ns.width))
                        else:
                            from rich.text import Text

                            live.update(Text("waiting for the first agent call…", style="dim"))
                    elif run.refresh():
                        live.update(build_tree(run, full=ns.full, width=ns.width))
                    time.sleep(0.15)
        except KeyboardInterrupt:
            return 0
    path = find_run(ns.run)
    if path is None:
        print("No recorded runs. Record one with: inspectai lineage run script.py", file=sys.stderr)
        return 1
    _print_run(path, ns)
    return 0


def cmd_lineage_list(ns: argparse.Namespace) -> int:
    import time

    from .lineage import Run, list_runs

    runs = list_runs()
    if not runs:
        print("No recorded runs.")
        return 0
    for path in runs[-ns.limit:]:
        run = Run(path)
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run.start)) if run.start else "?"
        argv = " ".join(run.info.get("argv", []))
        print(f"{run.id}  {when}  {len(run.calls):4d} calls  {argv}")
    return 0


def cmd_lineage_traces(ns: argparse.Namespace) -> int:
    import time

    from .lineage import recent_traces

    traces = recent_traces(ns.limit)
    if not traces:
        print("No traced requests yet. Send one with: inspectai lineage request URL")
        return 0
    for trace_id, t, first in traces:
        print(f"{trace_id}  {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))}  {first}")
    return 0


def _parse_headers(items: Optional[List[str]]) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for item in items or []:
        if ":" not in item:
            raise SystemExit(f"error: header must look like 'Name: value', got {item!r}")
        k, v = item.split(":", 1)
        headers[k.strip()] = v.strip()
    return headers


def _read_data(value: Optional[str]) -> Optional[bytes]:
    if value is None:
        return None
    if value.startswith("@"):
        if value == "@-":
            return sys.stdin.buffer.read()
        with open(value[1:], "rb") as fh:
            return fh.read()
    return value.encode("utf-8")


def cmd_lineage_request(ns: argparse.Namespace) -> int:
    import json
    import time

    from . import carry, lineage, webtrace
    from .lineage import Recorder, Trace, payload_view

    data = _read_data(ns.data)
    if ns.json_body is not None:
        data = _read_data(ns.json_body)
    headers = _parse_headers(ns.header)
    if data is not None and not any(k.lower() == "content-type" for k in headers):
        stripped = data.lstrip()[:1]
        if ns.json_body is not None or stripped in (b"{", b"["):
            headers["Content-Type"] = "application/json"
    method = (ns.method or ("POST" if data is not None else "GET")).upper()
    body_obj: Any = None
    if data is not None:
        try:
            body_obj = json.loads(data.decode("utf-8"))
        except ValueError:
            body_obj = data.decode("utf-8", "replace")

    trace_id = webtrace.new_trace_id()
    payload = carry.Payload(trace_id, budget=ns.budget)
    rec = Recorder([], max_len=ns.max_len, web=False)
    rec.start()
    t_token = lineage._trace.set(trace_id)
    pl_token = lineage._payload.set(payload)
    args = {"body": body_obj} if body_obj is not None else {"url": ns.url}
    started = rec.start_call("mock request", f"{method} {ns.url}", args)
    assert started is not None
    call_id, token, info = started
    root_entry = info["pentry"]

    carry_modes = {"header": ("header",), "body": ("body",), "both": ("header", "body")}[ns.carry]
    headers[webtrace.TRACE_HEADER] = trace_id
    headers[webtrace.PARENT_HEADER] = f"{rec.run_id}:{call_id}"
    if "header" in carry_modes:
        headers[carry.HEADER] = payload.encode(caller=root_entry)
    if "body" in carry_modes or ns.instruct:
        if not isinstance(body_obj, dict):
            raise SystemExit("error: --carry body and --instruct need a JSON object body (-d '{...}')")
        body_obj[carry.BODY_FIELD] = payload.to_dict(caller=root_entry)
        if ns.instruct:
            current = body_obj.get(ns.instruct)
            body_obj[ns.instruct] = (f"{current}\n\n" if current else "") + carry.INSTRUCTION
        data = json.dumps(body_obj).encode("utf-8")
    if ns.window:
        from .terminal import open_in_new_terminal

        open_in_new_terminal([sys.executable, "-m", "inspectai", "lineage", "show", "--trace", trace_id, "--follow"])
    print(f"→ {method} {ns.url}   trace {trace_id}", file=sys.stderr)
    status: Optional[int] = None
    try:
        status, resp_headers, resp_body = webtrace.send_request(ns.url, method, data, headers, timeout=ns.timeout)
    except Exception as exc:
        rec.end_call(call_id, token, info, error=exc)
        lineage._payload.reset(pl_token)
        lineage._trace.reset(t_token)
        rec.stop()
        print(f"error: request failed: {exc}", file=sys.stderr)
        return 2
    text = resp_body.decode("utf-8", "replace")

    # 1. The lineage record carried back in the response (works across machines and languages).
    returned = None
    for k, v in resp_headers.items():
        if k.lower() == carry.HEADER.lower():
            returned = carry.Payload.decode(v)
    if returned is None:
        try:
            returned = carry.find_in_body(json.loads(text))
        except ValueError:
            returned = carry.find_in_body(text)
    if returned is not None:
        payload.merge(returned)
    rec.end_call(call_id, token, info, result=f"HTTP {status}: {text}", raw_result=True)
    lineage._payload.reset(pl_token)
    lineage._trace.reset(t_token)
    rec.stop()
    print(f"← HTTP {status}  {text[:ns.max_len] + ('…' if len(text) > ns.max_len else '')}", file=sys.stderr)
    print(file=sys.stderr)

    if returned is not None and len(payload.entries) > 1:
        from .lineage import runs_dir

        with open(os.path.join(runs_dir(), f"{trace_id}.carried.json"), "w", encoding="utf-8") as fh:
            json.dump(payload.to_dict(), fh)
        if ns.json:
            print(json.dumps(payload.to_dict(), indent=2))
        else:
            _print_run(payload_view(payload), ns)
        print(f"\ntrace id: {trace_id}   (inspectai lineage show --trace {trace_id})", file=sys.stderr)
        return 0 if status is not None and status < 400 else 1

    # 2. No record came back: fall back to run files written by services on this machine.
    trace = Trace(trace_id, since=time.time() - 5)
    quiet_since = time.time()
    deadline = time.time() + ns.timeout
    while time.time() < deadline:
        if trace.refresh():
            quiet_since = time.time()
        if time.time() - quiet_since >= ns.wait and (trace.finished or time.time() - quiet_since >= ns.wait * 3):
            break
        time.sleep(0.1)
    if len(trace.calls) <= 1:
        print(
            "No lineage came back in the response, and no service on this machine recorded this request.\n"
            "Python services: start them with `inspectai lineage serve -- ...` (inspectai installed in their "
            "environment). Other agents: they must return the \"_lineage\" record (see `--instruct`, and "
            "docs/lineage-payload.md).",
            file=sys.stderr,
        )
    _print_run(trace, ns)
    print(f"\ntrace id: {trace_id}   (inspectai lineage show --trace {trace_id})", file=sys.stderr)
    return 0 if status is not None and status < 400 else 1


def cmd_lineage_serve(ns: argparse.Namespace) -> int:
    import json
    import shutil
    import subprocess

    from .hook import install_hook
    from .lineage import DEFAULT_PATTERNS, ENV_CONFIG

    cmd = list(ns.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("usage: inspectai lineage serve [-a PATTERN]... -- COMMAND [ARGS...]\n"
                         "  e.g. inspectai lineage serve -- uvicorn app:app --port 8000")
    if cmd[0].endswith(".py"):
        cmd = [sys.executable, *cmd]
    elif shutil.which(cmd[0]) is None:
        raise SystemExit(f"error: command not found: {cmd[0]}")
    if not install_hook():
        raise SystemExit("error: could not install the start-up hook (site-packages is not writable)")
    patterns = (ns.agents or []) + ([] if ns.no_defaults else DEFAULT_PATTERNS)
    config = {"patterns": patterns, "max_len": ns.max_len, "only_traced": not ns.all_calls,
              "trace_all": ns.all_requests, "files": not ns.no_files}
    env = dict(os.environ)
    env[ENV_CONFIG] = json.dumps(config)
    print(f"inspectai: recording agent calls for traced requests ({', '.join(patterns) or 'decorated functions only'})",
          file=sys.stderr)
    print("inspectai: send a mock request with: inspectai lineage request URL -d '{...}'", file=sys.stderr)
    import signal

    child = subprocess.Popen(cmd, env=env)

    def forward(signum, _frame):
        # Stopping `inspectai lineage serve` stops the server it started.
        try:
            child.send_signal(signum)
        except OSError:
            pass

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), forward)
    try:
        return child.wait()
    except KeyboardInterrupt:
        try:
            return child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            return 130


def cmd_lineage_watch(ns: argparse.Namespace) -> int:
    from .hook import install_hook
    from .lineage import DEFAULT_PATTERNS, save_agent_config

    patterns = (ns.agents or []) + ([] if ns.no_defaults else DEFAULT_PATTERNS)
    save_agent_config(patterns, max_len=ns.max_len)
    hook = install_hook()
    print("Recording agent calls in every Python process of this environment:")
    for p in patterns:
        print(f"  {p}")
    if hook:
        print("Run your program as usual, then: inspectai lineage show")
    else:
        print("Could not install the start-up hook; use `inspectai lineage run script.py` instead.")
    return 0


def cmd_lineage_unwatch(ns: argparse.Namespace) -> int:
    from .lineage import clear_agent_config

    print("Stopped recording agent calls." if clear_agent_config() else "Agent call recording was not on.")
    return 0


def _add_pattern_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-a", "--agent", dest="agents", action="append", metavar="PATTERN",
                   help="function to track, as a glob on Class.method or module.Class.method (repeatable)")
    p.add_argument("--no-defaults", action="store_true",
                   help="track only the -a patterns, not the default *Agent.run/invoke/... patterns")
    p.add_argument("--max-len", type=int, default=200, help="shorten argument and result text to this length")


def _add_show_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--full", action="store_true", help="show every argument and result on its own line")
    p.add_argument("--timeline", action="store_true", help="flat time-ordered list of calls and returns")
    p.add_argument("--json", action="store_true", help="print the call tree as JSON")
    p.add_argument("--width", type=int, default=70, help="characters of argument / result text per call")


def _silence_library_warnings() -> None:
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("transformers", "huggingface_hub", "torch"):
        logging.getLogger(name).setLevel(logging.ERROR)


def progress_hint(path: str) -> bool:
    from .model.formats import _HF_ID

    return not os.path.exists(os.path.expanduser(path)) and bool(_HF_ID.match(path))


def cmd_model(args: argparse.Namespace) -> int:
    try:
        from .model import ModelFormatError, inspect, open_model
        from .model.report import render
    except ImportError as exc:  # numpy missing
        print(f"inspectai model needs numpy: pip install numpy ({exc})", file=sys.stderr)
        return 2
    from rich.console import Console

    err = Console(stderr=True, highlight=False)
    if args.no_warnings:
        _silence_library_warnings()
    try:
        if progress_hint(args.path):
            err.print(f"[dim]{args.path} is not a local path; downloading it from Hugging Face ...")
        model = open_model(args.path)
    except ModelFormatError as exc:
        err.print(f"[red]{exc}")
        return 2
    for f in args.codec or []:
        if not os.path.isfile(f):
            err.print(f"[red]{f}: no such codec file.[/red] --codec takes the path to a Python file you wrote "
                      "with encode(x) and decode(data, n); see examples/models/my_codec.py. Leave --codec out "
                      "to inspect the model on its own.")
            return 2
    quiet = args.json or not sys.stderr.isatty()
    status = None if quiet else err.status("reading the model")

    def progress(msg: str) -> None:
        if status is not None:
            status.update(msg)

    if status is not None:
        status.start()
    try:
        report = inspect(model, sample=args.sample, full=args.full, bench_weights=args.bench_weights,
                         repeat=args.repeat, bench=not args.no_bench, codec_files=args.codec,
                         top=args.top, progress=progress, run=args.run,
                         run_options={"device": args.device, "batch": args.batch, "seq": args.seq,
                                      "gen_tokens": args.gen_tokens, "repeat": args.run_repeat,
                                      "train": not args.no_train, "train_steps": args.train_steps})
    except (ValueError, OSError) as exc:
        if status is not None:
            status.stop()
        err.print(f"[red]{exc}")
        return 2
    finally:
        if status is not None:
            status.stop()
    if args.no_warnings:
        dropped = [i for i in report.get("insights", []) if i["level"] == "warn"]
        report["insights"] = [i for i in report.get("insights", []) if i["level"] != "warn"]
        report["warnings_hidden"] = len(dropped)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        render(report, max_layers=args.max_layers)
        if args.save:
            err.print(f"[dim]Saved the full report to {args.save}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inspectai",
        description="Measure CPU, memory and GPU usage while specific lines of a Python file run.",
    )
    p.add_argument("--version", action="version", version=f"inspectai {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    w = sub.add_parser("watch", help="watch a line range: inspectai watch FROM_LINE TO_LINE FILE")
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

    md = sub.add_parser("model", help="inspect a model file: storage, architecture, weights and decode speed")
    md.add_argument("path", help="your model: a .safetensors, .gguf, .onnx, .pt/.pth/.bin, .npy/.npz file, "
                    "a model folder, or a Hugging Face model id such as gpt2 (downloaded with huggingface_hub)")
    md.add_argument("--json", action="store_true", help="print the whole report as JSON instead")
    md.add_argument("--save", metavar="FILE", help="also write the whole report as JSON to FILE")
    md.add_argument("--sample", type=int, default=20_000_000, metavar="N",
                    help="weights to sample for the histogram (default 20,000,000)")
    md.add_argument("--full", action="store_true", help="read every weight instead of a sample")
    md.add_argument("--bench-weights", type=int, default=1_000_000, metavar="N",
                    help="weights to decode in the speed test (default 1,000,000)")
    md.add_argument("--repeat", type=int, default=7, help="decode runs per codec; the median is shown (default 7)")
    md.add_argument("--codec", action="append", metavar="FILE.py",
                    help="optional: also time your own codec, a Python file you write with encode(x) and "
                    "decode(data, n) (example: examples/models/my_codec.py); repeatable")
    md.add_argument("--no-bench", action="store_true", help="skip the decode speed test")
    md.add_argument("--top", type=int, default=15, help="largest tensors to list (default 15)")
    md.add_argument("--max-layers", type=int, default=40, help="layers to show before folding the table")
    md.add_argument("--run", action="store_true",
                    help="also run the model (needs torch and transformers) to measure inference and training time")
    md.add_argument("--device", default="auto", help="where to run with --run: auto, cpu, cuda or mps (default auto)")
    md.add_argument("--batch", type=int, default=1, help="batch size for --run (default 1)")
    md.add_argument("--seq", type=int, default=128, help="tokens per sequence for --run (default 128)")
    md.add_argument("--gen-tokens", type=int, default=32, help="tokens to generate per run for --run (default 32)")
    md.add_argument("--run-repeat", type=int, default=10, help="timed forward passes per dtype for --run (default 10)")
    md.add_argument("--train-steps", type=int, default=5, help="timed training steps for --run (default 5)")
    md.add_argument("--no-train", action="store_true", help="with --run, skip the training measurement")
    md.add_argument("--no-warnings", action="store_true",
                    help="leave warning-level insights out of the terminal report and the --json output, "
                    "and silence warnings printed by torch, transformers and huggingface_hub")
    md.set_defaults(func=cmd_model)

    lg = sub.add_parser("lineage", help="record and show which agent called which, with what data")
    lsub = lg.add_subparsers(dest="lineage_command", required=True)
    lr = lsub.add_parser("run", help="run a script and record agent calls")
    _add_pattern_args(lr)
    _add_show_args(lr)
    lr.add_argument("--window", action="store_true", help="show the call tree live in a new terminal window")
    lr.add_argument("-q", "--quiet", action="store_true", help="don't print the tree at the end")
    lr.add_argument("script", nargs=argparse.REMAINDER)
    lr.set_defaults(func=cmd_lineage_run)
    ls_ = lsub.add_parser("show", help="show the call tree of a recorded run")
    ls_.add_argument("run", nargs="?", default="latest", help="run id (or a unique part of it); default: latest")
    ls_.add_argument("--follow", action="store_true", help="keep updating while the run is in progress")
    ls_.add_argument("--trace", help="show one traced request (from `lineage request`) across all processes")
    _add_show_args(ls_)
    ls_.set_defaults(func=cmd_lineage_show)
    ll = lsub.add_parser("list", help="list recorded runs")
    ll.add_argument("--limit", type=int, default=20)
    ll.set_defaults(func=cmd_lineage_list)
    lq = lsub.add_parser("request", help="send a mock request to a running system and show the agent calls it caused")
    lq.add_argument("url")
    lq.add_argument("-X", "--method", help="HTTP method (default: POST with data, else GET)")
    lq.add_argument("-d", "--data", help="request body; @file.json reads a file, @- reads stdin")
    lq.add_argument("--json", dest="json_body", metavar="DATA", help="like -d but always sends Content-Type: application/json")
    lq.add_argument("-H", "--header", action="append", help="extra header, 'Name: value' (repeatable)")
    lq.add_argument("--wait", type=float, default=1.0,
                    help="seconds without new calls before the tree is shown (default 1)")
    lq.add_argument("--timeout", type=float, default=120.0, help="give up after this many seconds")
    lq.add_argument("--max-len", type=int, default=200)
    lq.add_argument("--carry", choices=["header", "body", "both"], default="header",
                    help="send the lineage record in the X-Inspectai-Lineage header (default), "
                         "in the JSON body as \"_lineage\", or both")
    lq.add_argument("--instruct", metavar="FIELD",
                    help="append the lineage instructions for LLM agents to this string field of the JSON body "
                         "(implies the record is also put in the body)")
    lq.add_argument("--budget", type=int, default=4096, help="maximum size of the lineage record in bytes")
    lq.add_argument("--window", action="store_true", help="also show the tree live in a new terminal window")
    lq.add_argument("--full", action="store_true")
    lq.add_argument("--timeline", action="store_true")
    lq.add_argument("--json-out", dest="json", action="store_true", help="print the tree as JSON")
    lq.add_argument("--width", type=int, default=70)
    lq.set_defaults(func=cmd_lineage_request)
    lsv = lsub.add_parser("serve", help="start a system (web server, worker...) with agent call recording on")
    _add_pattern_args(lsv)
    lsv.add_argument("--all-requests", action="store_true",
                     help="trace every incoming request, not only those sent by `lineage request`")
    lsv.add_argument("--all-calls", action="store_true",
                     help="also record agent calls that happen outside a traced request")
    lsv.add_argument("--no-files", action="store_true",
                     help="write no run files; lineage only travels back inside the responses")
    lsv.add_argument("command", nargs=argparse.REMAINDER)
    lsv.set_defaults(func=cmd_lineage_serve)
    lt = lsub.add_parser("traces", help="list traced requests")
    lt.add_argument("--limit", type=int, default=20)
    lt.set_defaults(func=cmd_lineage_traces)
    lw = lsub.add_parser("watch", help="record agent calls whenever Python runs in this environment (start-up hook)")
    _add_pattern_args(lw)
    lw.set_defaults(func=cmd_lineage_watch)
    lsub.add_parser("unwatch", help="stop recording agent calls through the start-up hook").set_defaults(
        func=cmd_lineage_unwatch)
    return p


def _utf8_output() -> None:
    """Make sure tree lines, arrows and bars can be printed.

    On Windows, output that goes to a pipe or a file uses the ANSI code page
    (e.g. cp1252), which can't encode characters like → or █ and would crash the
    command. Such streams are switched to UTF-8; anything still unencodable is
    replaced rather than raising.
    """
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc == "utf8" or not hasattr(stream, "reconfigure"):
            continue
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main(argv: Optional[Iterable[str]] = None) -> int:
    _utf8_output()
    parser = build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return int(ns.func(ns) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
