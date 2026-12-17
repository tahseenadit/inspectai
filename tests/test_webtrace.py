"""Tracing a mock request through a running system."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from inspectai import lineage, webtrace
from inspectai.lineage import Recorder, Trace, list_runs

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def shape(calls):
    return [(c.agent, shape(c.children)) for c in calls]


class EchoAgent:
    def run(self, text):
        return text.upper()


def wsgi_app(environ, start_response):
    out = EchoAgent().run("hi")
    start_response("201 Created", [("Content-Type", "text/plain")])
    return [out.encode()]


@pytest.fixture
def recorder():
    rec = Recorder(["*Agent.run"], only_traced=True)
    rec.start()
    yield rec
    rec.stop()


def test_wsgi_middleware_traces_only_marked_requests(recorder):
    app = webtrace.wsgi_middleware(wsgi_app)
    environ = {"REQUEST_METHOD": "POST", "PATH_INFO": "/go", "QUERY_STRING": ""}
    app(dict(environ), lambda s, h: None)  # no trace header: nothing recorded
    assert not os.path.exists(recorder.path)
    app({**environ, "HTTP_X_INSPECTAI_TRACE": "t1", "HTTP_X_INSPECTAI_PARENT": "client:1"}, lambda s, h: None)
    trace = Trace("t1")
    assert shape(trace.roots) == [("request", [("EchoAgent", [])])]
    req = trace.roots[0]
    assert req.parent_key == "client:1"
    assert req.end["result"] == "HTTP 201"
    assert lineage._trace.get() is None  # context restored after the request


def test_asgi_middleware(recorder):
    async def app(scope, receive, send):
        EchoAgent().run("x")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    scope = {"type": "http", "method": "GET", "path": "/a", "query_string": b"q=1",
             "headers": [(b"x-inspectai-trace", b"t2")]}

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        pass

    asyncio.run(webtrace.asgi_middleware(app)(scope, receive, send))
    trace = Trace("t2")
    assert shape(trace.roots) == [("request", [("EchoAgent", [])])]
    assert trace.roots[0].args == {"method": "'GET'", "path": "'/a'", "query": "'q=1'"}


def test_trace_all_requests():
    rec = Recorder([], trace_all=True)
    rec.start()
    try:
        webtrace.wsgi_middleware(wsgi_app)({"REQUEST_METHOD": "GET", "PATH_INFO": "/x"}, lambda s, h: None)
    finally:
        rec.stop()
    assert len(lineage.recent_traces()) == 1


def test_outgoing_headers_carry_trace(recorder):
    assert webtrace.outgoing_headers() == {}
    token = lineage._trace.set("t3")
    try:
        started = recorder.start_call("a", "f", {})
        headers = webtrace.outgoing_headers()
        assert headers == {webtrace.TRACE_HEADER: "t3", webtrace.PARENT_HEADER: f"{recorder.run_id}:{started[0]}"}
        recorder.end_call(*started)
    finally:
        lineage._trace.reset(token)


def test_requests_library_is_patched(recorder):
    requests = pytest.importorskip("requests")
    sent = {}

    class Adapter(requests.adapters.BaseAdapter):
        def send(self, request, **kwargs):
            sent.update(request.headers)
            resp = requests.Response()
            resp.status_code = 200
            return resp

    session = requests.Session()
    session.mount("http://", Adapter())
    token = lineage._trace.set("t4")
    try:
        session.get("http://example.invalid/")
    finally:
        lineage._trace.reset(token)
    assert sent.get(webtrace.TRACE_HEADER) == "t4"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_worker_gets_its_own_run(recorder):
    pid = os.fork()
    if pid == 0:
        ok = recorder.pid == os.getpid() and recorder.run_id.split("-")[2] == str(os.getpid())
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_port(port, proc, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(proc.stdout.read())
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"server on {port} did not start")


def serve(args, lw_home, cwd):
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home))
    return subprocess.Popen([sys.executable, "-m", "inspectai", "lineage", "serve", *args], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")


def request(lw_home, *args):
    env = dict(os.environ, INSPECTAI_HOME=str(lw_home))
    return subprocess.run([sys.executable, "-m", "inspectai", "lineage", "request", "--wait", "0.5", *args],
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)


def test_fastapi_service_end_to_end(lw_home):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    port = free_port()
    os.environ["AGENT_SERVICE_URL"] = f"http://127.0.0.1:{port}"
    proc = serve(["--", sys.executable, "-m", "uvicorn", "agent_service:app", "--port", str(port)], lw_home, EXAMPLES)
    try:
        wait_for_port(port, proc)
        body = json.dumps({"goal": "g", "topics": ["a", "b"], "audience": "x"})
        result = request(lw_home, f"http://127.0.0.1:{port}/tasks", "-d", body, "--json-out")
        assert result.returncode == 0, result.stderr
        carried = json.loads(result.stdout)
    finally:
        proc.terminate()
        proc.wait(10)
        os.environ.pop("AGENT_SERVICE_URL", None)
    assert payload_names(carried) == EXPECTED_SERVICE_TREE
    root = [e for e in carried["n"] if e[1] is None][0]
    assert root[6].startswith("body={")


EXPECTED_SERVICE_TREE = [("mock request", [("request", [("orchestrator", [
    ("researcher", []), ("researcher", []), ("request", [("writer", [])]),
])])])]


def payload_names(data):
    entries = sorted(data["n"], key=lambda e: e[3])

    def kids(parent):
        return [(e[2], kids(e[0])) for e in entries if e[1] == parent]

    return kids(None)


def test_lineage_travels_between_machines_without_shared_files(tmp_path):
    """Two service instances with separate data folders, writing no files: the tree comes back in the response."""
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    port_a, port_b = free_port(), free_port()
    procs = []
    try:
        for port, home in ((port_b, tmp_path / "machine_b"), (port_a, tmp_path / "machine_a")):
            os.environ["AGENT_SERVICE_URL"] = f"http://127.0.0.1:{port_b}"
            procs.append(serve(["--no-files", "--", sys.executable, "-m", "uvicorn", "agent_service:app",
                                "--port", str(port)], home, EXAMPLES))
            wait_for_port(port, procs[-1])
        client_home = tmp_path / "client"
        result = request(client_home, f"http://127.0.0.1:{port_a}/tasks", "-d",
                         '{"goal": "g", "topics": ["a", "b"]}', "--json-out")
        assert result.returncode == 0, result.stderr
        carried = json.loads(result.stdout)
    finally:
        os.environ.pop("AGENT_SERVICE_URL", None)
        for p in procs:
            p.terminate()
            p.wait(10)
    assert payload_names(carried) == EXPECTED_SERVICE_TREE
    for home in ("machine_a", "machine_b"):
        runs = tmp_path / home / "runs"
        assert not runs.exists() or not any(runs.iterdir())


def test_service_without_inspectai_returns_lineage_in_body(lw_home):
    port = free_port()
    proc = subprocess.Popen([sys.executable, os.path.join(EXAMPLES, "foreign_agent.py"), str(port)],
                            env=dict(os.environ, INSPECTAI_DISABLE="1"))
    try:
        wait_for_port(port, proc)
        result = request(lw_home, f"http://127.0.0.1:{port}/review", "--carry", "body", "--instruct", "note",
                         "-d", '{"text": "hello"}', "--json-out")
    finally:
        proc.terminate()
        proc.wait(10)
    assert result.returncode == 0, result.stderr
    assert payload_names(json.loads(result.stdout)) == [("mock request", [("reviewer", [("summarizer", [])])])]


def test_flask_service_end_to_end(lw_home, tmp_path):
    pytest.importorskip("flask")
    port = free_port()
    app = tmp_path / "flask_app.py"
    app.write_text(textwrap.dedent(f"""
        from flask import Flask, request, jsonify

        app = Flask(__name__)

        class PlannerAgent:
            name = "planner"
            def run(self, goal):
                return [f"step for {{goal}}"]

        @app.post("/plan")
        def plan():
            return jsonify(PlannerAgent().run(request.get_json()["goal"]))

        if __name__ == "__main__":
            app.run(port={port})
    """))
    proc = serve(["--", str(app)], lw_home, str(tmp_path))
    try:
        wait_for_port(port, proc)
        result = request(lw_home, f"http://127.0.0.1:{port}/plan", "--json", '{"goal": "ship"}', "--timeline")
        assert result.returncode == 0, result.stderr
    finally:
        proc.terminate()
        proc.wait(10)
    assert "request → planner  goal='ship'" in result.stdout
    assert "planner → request  returned ['step for ship']" in result.stdout


def test_request_to_system_without_recording_says_so(lw_home, tmp_path):
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "http.server", "--bind", "127.0.0.1", str(port)], cwd=tmp_path,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=dict(os.environ, INSPECTAI_DISABLE="1"))
    try:
        wait_for_port(port, proc)
        result = request(lw_home, f"http://127.0.0.1:{port}/")
    finally:
        proc.terminate()
        proc.wait(10)
    assert "No lineage came back" in result.stderr
    assert len(list_runs()) == 1  # just the client side
