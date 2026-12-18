"""Enter/leave detection and session bookkeeping, on both tracing backends."""

import runpy
import sys
import threading
import time

import pytest

from inspectai.monitor import EventWriter, Monitor
from inspectai.registry import Watch, events_path, normalize_file
from inspectai.tracer import Tracer

from .conftest import read_events

BACKENDS = ["settrace"]
if hasattr(sys, "monitoring"):
    BACKENDS.insert(0, "monitoring")


class FakeReader:
    def __init__(self):
        self.calls = 0

    def read(self):
        self.calls += 1
        return {"cpu": 50.0, "rss": 1000 + self.calls, "cpu_count": 1, "threads": 1, "sys_mem": 1.0}


# Gaps outside the watched lines in these tests are long (0.5 s) because the
# sampler thread must get a turn to notice the leave, and on busy Windows CI
# runners it can be starved for well over 100 ms. Tests that need a session to
# have ended before going on wait for its end event instead of a fixed time.
def wait_for_ends(home, n, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if sum(1 for e in read_events(home) if e["type"] == "end") >= n:
                return
        except ValueError:  # a line being written right now
            pass
        time.sleep(0.02)


def run_watched(path, start, end, backend, interval=0.02, func=None):
    watch = Watch(file=normalize_file(path), start=start, end=end)
    monitor = Monitor([watch], interval=interval, writer=EventWriter(events_path()), reader_factory=FakeReader)
    tracer = Tracer([watch], monitor)
    tracer.start(backend)
    try:
        ns = runpy.run_path(path, run_name="__lw_test__")
        if func:
            func(ns)
    finally:
        tracer.stop()
        monitor.close()
    return watch


def sessions(home):
    events = read_events(home)
    return [e for e in events if e["type"] == "start"], [e for e in events if e["type"] == "end"], events


@pytest.mark.parametrize("backend", BACKENDS)
def test_simple_range_one_session(lw_home, write_script, backend):
    path = write_script(
        """
        import time
        def work():
            x = 1
            time.sleep(0.15)
            y = 2
            return x + y
        before = 1
        work()
        after = 2
        """
    )
    run_watched(path, 4, 5, backend)
    starts, ends, events = sessions(lw_home)
    assert len(starts) == 1 and len(ends) == 1
    summary = ends[0]["summary"]
    assert summary["entries"] == 1
    assert 0.12 <= summary["duration"] < 1.0
    assert ends[0]["session"] == 1
    assert any(e["type"] == "sample" for e in events)


@pytest.mark.parametrize("backend", BACKENDS)
def test_not_entered_means_no_events(lw_home, write_script, backend):
    path = write_script(
        """
        def never():
            return 1
        x = 2
        """
    )
    run_watched(path, 2, 2, backend)
    assert read_events(lw_home) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_loop_reentries_are_one_session(lw_home, write_script, backend):
    path = write_script(
        """
        total = 0
        for i in range(500):
            total += i
            total -= 1
        """
    )
    run_watched(path, 3, 3, backend, interval=0.05)
    starts, ends, _ = sessions(lw_home)
    assert len(ends) == 1
    assert ends[0]["summary"]["entries"] == 500


@pytest.mark.parametrize("backend", BACKENDS)
def test_separate_calls_are_separate_sessions(lw_home, write_script, backend):
    path = write_script(
        """
        import time
        def work():
            s = 0
            for i in range(5000):
                s += i
            return s
        """
    )

    def drive(ns):
        ns["work"]()
        wait_for_ends(lw_home, 1)
        ns["work"]()
        wait_for_ends(lw_home, 2)

    run_watched(path, 3, 6, backend, interval=0.02, func=drive)
    starts, ends, _ = sessions(lw_home)
    assert [e["session"] for e in ends] == [1, 2]


@pytest.mark.parametrize("backend", BACKENDS)
def test_hot_loop_silencing_still_sees_next_entry(lw_home, write_script, backend):
    # The first call runs well past the silence threshold; the second call must
    # still be detected after the events were restarted on leave.
    path = write_script(
        """
        def work(n):
            s = 0
            for i in range(n):
                s += i
            return s
        """
    )

    def drive(ns):
        ns["work"](100_000)
        wait_for_ends(lw_home, 1)
        ns["work"](10)
        wait_for_ends(lw_home, 2)

    run_watched(path, 2, 4, backend, interval=0.02, func=drive)
    _, ends, _ = sessions(lw_home)
    assert len(ends) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_time_in_callees_counts_as_inside(lw_home, write_script, backend):
    path = write_script(
        """
        import time
        def helper():
            time.sleep(0.2)
            return 1
        def work():
            a = helper()
            return a
        work()
        """
    )
    run_watched(path, 6, 6, backend)
    _, ends, _ = sessions(lw_home)
    assert len(ends) == 1
    assert ends[0]["summary"]["duration"] >= 0.18


@pytest.mark.parametrize("backend", BACKENDS)
def test_exception_unwinding_ends_session(lw_home, write_script, backend):
    path = write_script(
        """
        import time
        def boom():
            raise ValueError("x")
        def work():
            boom()
        try:
            work()
        except ValueError:
            pass
        time.sleep(0.5)
        """
    )
    run_watched(path, 5, 5, backend)
    _, ends, _ = sessions(lw_home)
    assert len(ends) == 1
    assert ends[0]["summary"]["duration"] < 0.12
    assert not ends[0]["exiting"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_generator_yield_leaves_range(lw_home, write_script, backend):
    path = write_script(
        """
        import time
        def gen():
            for i in range(2):
                yield i
        for _ in gen():
            time.sleep(0.5)
        """
    )
    run_watched(path, 3, 4, backend, interval=0.02)
    _, ends, _ = sessions(lw_home)
    # Time spent by the consumer while the generator is suspended is not inside.
    assert ends
    assert all(e["summary"]["duration"] < 0.12 for e in ends)


@pytest.mark.parametrize("backend", BACKENDS)
def test_threads_are_tracked(lw_home, write_script, backend):
    path = write_script(
        """
        import threading, time
        def work():
            time.sleep(0.15)
        def run():
            t = threading.Thread(target=work)
            t.start()
            t.join()
        """
    )
    run_watched(path, 3, 3, backend, func=lambda ns: ns["run"]())
    _, ends, _ = sessions(lw_home)
    assert len(ends) == 1
    assert ends[0]["summary"]["duration"] >= 0.12


def test_program_exit_inside_range_flushes(lw_home):
    watch = Watch(file="/nonexistent.py", start=1, end=2)
    monitor = Monitor([watch], interval=10, writer=EventWriter(events_path()), reader_factory=FakeReader)
    monitor.enter(watch.id, sys._getframe())
    time.sleep(0.05)
    monitor.close()
    ends = [e for e in read_events(lw_home) if e["type"] == "end"]
    assert len(ends) == 1 and ends[0]["exiting"] is True
    assert ends[0]["summary"]["duration"] >= 0.04


def test_monitor_never_raises_from_reader(lw_home):
    class Broken:
        def read(self):
            raise RuntimeError("nope")

    watch = Watch(file="/x.py", start=1, end=1)
    monitor = Monitor([watch], interval=0.01, writer=EventWriter(events_path()), reader_factory=Broken)
    monitor.enter(watch.id, sys._getframe())
    time.sleep(0.05)
    monitor.leave(watch.id)
    monitor._stop.set()
    errors = [e for e in read_events(lw_home) if e["type"] == "error"]
    assert errors and "nope" in errors[0]["message"]
    assert threading.active_count() >= 1
