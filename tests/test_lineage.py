"""Agent call lineage: who called whom, with what data."""

import asyncio
import os
import runpy
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import inspectai
from inspectai import lineage
from inspectai.lineage import Recorder, Run, list_runs

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "agents_demo.py")
AUTO = pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="pattern tracking of async code needs 3.12+")


def record(fn, patterns=("*Agent.run", "*Agent.arun")):
    rec = Recorder(list(patterns))
    rec.start()
    try:
        fn()
    finally:
        rec.stop()
    return Run(rec.path)


def shape(calls):
    return [(c.agent, shape(c.children)) for c in calls]


class Leaf:
    name = "leaf"

    def run(self, x):
        return x * 2


class LeafAgent:
    def run(self, x):
        return Leaf().run(x)


class BossAgent:
    def run(self, items):
        return [LeafAgent().run(i) for i in items]

    def run_threads(self, items):
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(LeafAgent().run, items))

    def run_raw_thread(self):
        out = []

        class Worker(threading.Thread):
            def run(self_inner):  # subclass that overrides run()
                out.append(LeafAgent().run(5))

        t = Worker()
        t.start()
        t.join()
        return out

    def run_failing(self):
        return BrokenAgent().run(1)


class BrokenAgent:
    def run(self, x):
        raise ValueError("bad input")


def test_nested_calls_and_data():
    run = record(lambda: BossAgent().run([1, 2]))
    assert shape(run.roots) == [("BossAgent", [("LeafAgent", []), ("LeafAgent", [])])]
    boss = run.roots[0]
    assert boss.args == {"items": "[1, 2]"}
    assert boss.end["result"] == "[2, 4]"
    assert [c.args["x"] for c in boss.children] == ["1", "2"]
    assert boss.end["duration"] >= 0
    # `Leaf.run` does not match *Agent.run, so it is not recorded
    assert len(run.calls) == 3


def test_thread_pool_and_thread_subclass_keep_parent():
    run = record(lambda: BossAgent().run_threads([1, 2, 3]), patterns=["*Agent.run", "*Agent.run_threads"])
    boss = run.roots[0]
    assert len(boss.children) == 3 and all(c.agent == "LeafAgent" for c in boss.children)
    assert all(c.thread != "MainThread" for c in boss.children)

    run = record(lambda: BossAgent().run_raw_thread(), patterns=["*Agent.run", "*Agent.run_raw_thread"])
    assert shape(run.roots) == [("BossAgent", [("LeafAgent", [])])]


def test_exceptions_are_recorded():
    def go():
        with pytest.raises(ValueError):
            BossAgent().run_failing()

    run = record(go, patterns=["*Agent.run", "*Agent.run_failing"])
    boss = run.roots[0]
    if hasattr(sys, "monitoring"):
        assert "ValueError" in boss.end["error"]
        assert "bad input" in boss.children[0].end["error"]
    else:  # the profiler fallback knows that it raised, not what
        assert "raised" in boss.end["error"] and "raised" in boss.children[0].end["error"]
    assert "result" not in boss.end


def test_threads_are_unpatched_after_stop():
    original = threading.Thread.start
    record(lambda: None)
    assert threading.Thread.start is original


@AUTO
def test_async_gather_parents():
    class Sub:
        name = "sub"

        async def arun(self, n):
            await asyncio.sleep(0.01 * n)
            return n

    class TopAgent:
        async def arun(self):
            return await asyncio.gather(Sub().arun(2), Sub().arun(1))

    run = record(lambda: asyncio.run(TopAgent().arun()), patterns=["*Agent.arun", "*Sub.arun"])
    assert shape(run.roots) == [("TopAgent", [("sub", []), ("sub", [])])]
    assert run.roots[0].end["result"] == "[2, 1]"


def test_decorator_sync_and_async_and_noop_when_off():
    @inspectai.agent("planner")
    def plan(goal, steps=2):
        return execute(goal)

    @inspectai.agent()
    async def execute_async(goal):
        await asyncio.sleep(0)
        return goal.upper()

    @inspectai.agent("executor")
    def execute(goal):
        return asyncio.run(execute_async(goal))

    assert plan("x") == "X"  # recording off: plain call
    run = record(lambda: plan("ship it"), patterns=[])
    assert shape(run.roots) == [("planner", [("executor", [("test_decorator_sync_and_async_and_noop_when_off.<locals>.execute_async", [])])])]
    assert run.roots[0].args == {"goal": "'ship it'"}
    assert run.roots[0].end["result"] == "'SHIP IT'"


def test_long_values_are_shortened():
    class BigAgent:
        def run(self, text):
            return text

    run = record(lambda: BigAgent().run("y" * 10_000))
    assert len(run.roots[0].args["text"]) < 300


def test_no_calls_means_no_run_file():
    before = len(list_runs())
    record(lambda: sum(range(10)))
    assert len(list_runs()) == before


@AUTO
def test_demo_script_lineage_and_cli(lw_home, capsys):
    from inspectai import cli

    code = cli.main(["lineage", "run", "-q", "-a", "*search_tool", EXAMPLE, "--async"])
    assert code == 0
    run = Run(list_runs()[-1])
    assert shape(run.roots) == [(
        "orchestrator",
        [("researcher", [("search_tool", [])]), ("researcher", [("search_tool", [])]), ("writer", [])],
    )]
    assert cli.main(["lineage", "show", "--timeline"]) == 0
    out = capsys.readouterr().out
    assert "orchestrator → researcher  topic='lithium-ion cost trends'" in out
    assert cli.main(["lineage", "show", "--json"]) == 0
    assert '"agent": "orchestrator"' in capsys.readouterr().out
    assert cli.main(["lineage", "list"]) == 0


def test_startup_hook_records_lineage(lw_home, tmp_path):
    from inspectai import hook

    lineage.save_agent_config(["*Agent.run"])
    sitedir = tmp_path / "fake_site"
    sitedir.mkdir()
    (sitedir / hook.PTH_NAME).write_text(hook.PTH_LINE)
    code = (
        "import site, runpy, sys\n"
        f"site.addsitedir({str(sitedir)!r})\n"
        f"sys.argv = [{EXAMPLE!r}]\n"
        f"runpy.run_path({EXAMPLE!r}, run_name='__main__')\n"
    )
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert proc.returncode == 0, proc.stderr
    runs = list_runs()
    assert len(runs) == 1
    assert shape(Run(runs[0]).roots) == [("orchestrator", [("researcher", []), ("researcher", []), ("writer", [])])]
