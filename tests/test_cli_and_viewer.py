import os
import subprocess
import sys
import textwrap

import pytest

from inspectai import cli, hook, registry
from inspectai.metrics import MetricsReader
from inspectai.viewer import ViewerState, describe_event, fmt_bytes, follow, sparkline

from .conftest import read_events


def test_registry_roundtrip(write_script):
    path = write_script("x = 1\n")
    w = registry.add_watch(path, 1, 1, label="first")
    again = registry.add_watch(path, 1, 1)
    assert again.id == w.id  # same range is not added twice
    assert [x.id for x in registry.load_watches()] == [w.id]
    assert registry.remove_watch(w.id).id == w.id
    assert registry.load_watches() == []
    registry.add_watch(path, 1, 1)
    assert registry.clear_watches() == 1


def test_parse_watch_args_both_orders():
    assert cli._parse_watch_args(["3", "9", "a.py"]) == (3, 9, "a.py")
    assert cli._parse_watch_args(["a.py", "3", "9"]) == (3, 9, "a.py")
    with pytest.raises(SystemExit):
        cli._parse_watch_args(["a.py", "x", "9"])


def test_validate_warns_on_comment_only_range(write_script):
    path = write_script(
        """
        x = 1
        # just a comment

        y = 2
        """
    )
    assert cli._validate(path, 1, 1) == []
    warnings = cli._validate(path, 2, 3)
    assert warnings and "no executable code" in warnings[0]
    with pytest.raises(SystemExit):
        cli._validate(path, 5, 2)
    with pytest.raises(SystemExit):
        cli._validate(path + ".missing", 1, 1)


def test_watch_command_registers_and_installs_hook(write_script, tmp_path, capsys):
    path = write_script("x = 1\ny = 2\n")
    assert cli.main(["watch", "1", "2", path, "--no-window"]) == 0
    out = capsys.readouterr().out
    assert "Watching target.py:1-2" in out
    assert os.path.exists(tmp_path / "site" / hook.PTH_NAME)
    assert cli.main(["list"]) == 0
    assert "target.py" in capsys.readouterr().out
    cli.main(["clear", "--unhook"])
    assert not os.path.exists(tmp_path / "site" / hook.PTH_NAME)


def test_pth_line_is_harmless_when_package_missing():
    # Simulate an uninstalled package: the .pth line must not raise.
    code = hook.PTH_LINE.replace("inspectai._bootstrap", "inspectai_does_not_exist._bootstrap")
    exec(code, {})


def _run_python(code, env_home, cwd):
    env = dict(os.environ, INSPECTAI_HOME=str(env_home), INSPECTAI_NO_WINDOW="1")
    return subprocess.run([sys.executable, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)


def test_startup_hook_end_to_end(lw_home, write_script, tmp_path):
    """A plain script run picks up the watch through the .pth start-up hook."""
    script = write_script(
        """
        import time
        def work():
            data = bytearray(20 * 1024 * 1024)
            time.sleep(0.3)
            return len(data)
        print(work())
        """
    )
    registry.add_watch(script, 3, 5)
    sitedir = tmp_path / "fake_site"
    sitedir.mkdir()
    (sitedir / hook.PTH_NAME).write_text(hook.PTH_LINE)
    # site.addsitedir processes .pth files exactly as interpreter start-up does.
    code = textwrap.dedent(
        f"""
        import site, runpy, sys
        site.addsitedir({str(sitedir)!r})
        sys.argv = [{script!r}]
        runpy.run_path({script!r}, run_name="__main__")
        """
    )
    proc = _run_python(code, lw_home, str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    events = read_events(lw_home)
    ends = [e for e in events if e["type"] == "end"]
    assert len(ends) == 1, events
    s = ends[0]["summary"]
    assert s["duration"] >= 0.25
    assert s["rss_peak"] >= s["rss_start"]


def test_run_command_end_to_end(lw_home, write_script, tmp_path):
    script = write_script(
        """
        import sys, time
        def work():
            time.sleep(0.2)
        work()
        sys.exit(3)
        """
    )
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home), INSPECTAI_DISABLE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "inspectai", "run", "--no-window", "-l", "3", "3", script],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert proc.returncode == 3, proc.stderr
    ends = [e for e in read_events(lw_home) if e["type"] == "end"]
    assert len(ends) == 1 and ends[0]["summary"]["duration"] >= 0.15


def test_metrics_reader_reports_process_usage():
    reader = MetricsReader(gpu=False)
    first = reader.read()
    assert first["rss"] > 0
    sum(i * i for i in range(300_000))
    import time

    time.sleep(0.03)
    second = reader.read()
    assert second["cpu"] is not None and second["cpu"] >= 0


def test_viewer_formats_and_state():
    assert fmt_bytes(1536) == "1.5 KB"
    assert fmt_bytes(-2048, signed=True) == "-2.0 KB"
    assert sparkline([0, 1, 2]) == "▁▄█"
    base = {"pid": 1, "watch": "w", "where": "a.py:1-2", "session": 1}
    state = ViewerState()
    state.apply({**base, "type": "start", "sample": {"cpu": None, "rss": 100}})
    state.apply({**base, "type": "sample", "sample": {"cpu": 50.0, "rss": 300}, "elapsed": 0.5, "entries": 2})
    row = state.rows[(1, "w")]
    assert row.status == "inside" and row.entries == 2
    end = {**base, "type": "end", "summary": {"duration": 0.6, "entries": 2, "cpu_avg": 50.0, "rss_peak": 300, "rss_delta": 200}, "sample": {"cpu": 1.0, "rss": 300}}
    state.apply(end)
    assert row.status == "done" and state.finished[0] is end
    assert "LEAVE" in describe_event(end)
    assert "ENTER" in describe_event({**base, "type": "start", "sample": {"rss": 1}})


def test_follow_reads_appended_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    gen = follow(str(path), poll=0.01, stop_after=2)
    assert next(gen) is None  # file does not exist yet
    path.write_text('{"type": "start", "n": 1}\n{"type": "end"')
    got = [e for e in (next(gen) for _ in range(3)) if e]
    assert got == [{"type": "start", "n": 1}]
    with open(path, "a") as fh:
        fh.write(', "n": 2}\n')
    got = [e for e in (next(gen) for _ in range(3)) if e]
    assert got == [{"type": "end", "n": 2}]


@pytest.mark.parametrize("width", [80, 160])
def test_dashboard_renders(width):
    from rich.console import Console

    from inspectai.viewer import _render

    state = ViewerState()
    base = {"pid": 7, "watch": "w", "where": "train.py:10-20", "session": 1}
    state.apply({**base, "type": "start", "sample": {"cpu": 12.0, "rss": 10_000_000, "gpu": [{"index": 0, "util": 90, "proc_mem": 2_000_000_000}]}})
    console = Console(width=width, record=True)
    console.print(_render(state, width))
    text = console.export_text()
    assert "train.py:10-20" in text and "gpu0 90%" in text
