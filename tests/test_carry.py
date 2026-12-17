import json

from inspectai.carry import BODY_FIELD, INSTRUCTION, Payload, continue_from, find_in_body


def test_roundtrip_and_compression():
    p = Payload("abc")
    root = p.begin("client", None, "x" * 50)
    child = p.begin("agent", root, {"q": 1})
    p.end(child, result="done")
    p.end(root, result="ok")
    for compress in (True, False):
        q = Payload.decode(p.encode(caller=root, compress=compress))
        assert q.trace == "abc" and q.caller == root
        assert q.entries[child][1] == root and q.entries[child][7] == "done"


def test_size_cap_is_respected():
    p = Payload("big", budget=4096)
    parent = p.begin("orchestrator", None, "start")
    # 800 entries: their random ids alone are too much to fit in 4 KB even compressed. (With 400,
    # Windows' coarse clock gave every entry the same timestamps, which compressed well enough to fit.)
    for i in range(800):
        e = p.begin(f"agent-{i}", parent, f"input {i} " + "y" * 200)
        p.end(e, result="z" * 200)
    encoded = p.encode()
    assert len(encoded) <= 4096
    back = Payload.decode(encoded)
    assert parent in back.entries  # the root survives
    assert back.dropped > 0 and len(back.entries) + back.dropped == 801


def test_merge_keeps_finished_versions_and_shifts_time():
    a = Payload("t", t0=1000)
    root = a.begin("root", None)
    b = Payload.from_dict(json.loads(a.encode(compress=False)))
    b.t0 = 1000
    child = b.begin("child", root)
    b.end(child, result="r")
    a.merge(b)
    assert a.entries[child][7] == "r" and a.entries[root][4] is None
    a.merge(Payload("other-trace"))  # different trace: ignored
    assert len(a.entries) == 2


def test_find_in_body_variants():
    p = Payload("t")
    p.begin("x", None)
    as_dict = p.to_dict()
    assert find_in_body({"result": {BODY_FIELD: as_dict}}).trace == "t"
    assert find_in_body({BODY_FIELD: p.encode()}).trace == "t"
    llm_text = f"Here is my answer.\n\n{BODY_FIELD}: {json.dumps(as_dict)}\nThanks"
    assert find_in_body({"answer": llm_text}).trace == "t"
    assert find_in_body({"nothing": 1}) is None
    assert "_lineage" in INSTRUCTION


def test_continue_from_queue_message():
    from inspectai.lineage import Recorder

    p = Payload("q1")
    root = p.begin("producer", None)
    message = {"job": 1, BODY_FIELD: p.to_dict(caller=root)}
    rec = Recorder([], files=False)
    rec.start()
    try:
        with continue_from(message) as carried:
            started = rec.start_call("worker", "jobs.handle", {"job": 1})
            rec.end_call(*started, result="ok")
    finally:
        rec.stop()
    worker = [e for e in carried.entries.values() if e[2] == "worker"][0]
    assert worker[1] == root and worker[7] == "ok"


def test_new_entries_never_reuse_an_id(monkeypatch):
    import inspectai.carry as carry

    ids = iter(["aaaaaa", "aaaaaa", "bbbbbb"])
    monkeypatch.setattr(carry, "new_id", lambda: next(ids))
    p = Payload("t")
    first = p.begin("a", None)
    second = p.begin("b", first)
    assert first != second and len(p.entries) == 2
