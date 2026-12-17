import json

import numpy as np
import pytest

from inspectai.model import inspect, open_model
from inspectai.model import stats as S
from inspectai.model.runtime import available


def test_stats_compare():
    rng = np.random.default_rng(0)
    a = rng.normal(10, 0.2, 20)
    b = rng.normal(13, 0.2, 20)
    c = S.compare(a, b)
    assert 1.25 < c["ratio"] < 1.35 and c["significant"] and c["p_value"] < 0.001
    same = S.compare(a, rng.normal(10, 0.2, 20))
    assert not same["significant"]
    s = S.summary(a)
    assert s["ci95_median"][0] <= s["median"] <= s["ci95_median"][1]


def test_mann_whitney_matches_known_value():
    # Two fully separated groups of 5: exact two-sided p is 0.0079; normal approximation ~0.012.
    p = S.mann_whitney_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert 0.005 < p < 0.02


def test_not_runnable_without_config(tmp_path):
    p = tmp_path / "w.npz"
    np.savez(p, a=np.ones((4, 4), np.float32))
    ok, why = available(open_model(str(p)))
    assert not ok and "numpy" in why
    r = inspect(open_model(str(p)), bench=False, run=True)
    assert "run" not in r and r["run_unavailable"]
    assert any("not measured" in i["text"] for i in r["insights"])


@pytest.fixture(scope="module")
def tiny_fp16(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("tiny16")
    cfg = transformers.GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=300, n_positions=64,
                                  bos_token_id=0, eos_token_id=0)
    transformers.GPT2LMHeadModel(cfg).to(torch.float16).save_pretrained(str(d))
    return d


def test_run_tiny_model(tiny_fp16):
    r = inspect(open_model(str(tiny_fp16)), bench_weights=20_000, repeat=2, run=True,
                run_options={"device": "cpu", "seq": 32, "gen_tokens": 4, "repeat": 4, "train_steps": 2})
    run = r["run"]
    assert run["stored_dtype"] == "float16" and run["device"] == "cpu"
    names = [x["compute_dtype"] for x in run["inference"]]
    assert names == ["float16", "float32"]
    for x in run["inference"]:
        assert "error" not in x, x
        assert x["forward"]["n"] == 4 and x["prefill_tokens_per_s"] > 0 and x["decode_tokens_per_s"] > 0
    fp16, fp32 = run["inference"]
    assert fp32["param_bytes_in_memory"] == 2 * fp16["param_bytes_in_memory"]
    assert "forward" in run["inference_compare"]
    tr = run["training"]
    assert [t["autocast"] for t in tr] == [None, "float16"]
    assert all(t["step"]["n"] == 2 and t["tokens_per_s"] > 0 for t in tr if "error" not in t)
    di = r["decode_impact"]
    assert di["rows"] and all(0 <= x["share_pct"] <= 100 for x in di["rows"])
    texts = " ".join(i["text"] for i in r["insights"])
    assert "stored as F16" in texts and "forward pass in FP16" in texts
    json.dumps(r)


def test_run_hint_without_flag(tiny_fp16):
    r = inspect(open_model(str(tiny_fp16)), bench=False)
    assert "run" not in r and "--run" in r["run_hint"]
