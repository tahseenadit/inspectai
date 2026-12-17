import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from inspectai.model import open_model, inspect
from inspectai.model.analyze import category


def _gpt2(L=3, d=64, V=500, P=32, seed=0):
    rng = np.random.default_rng(seed)
    shapes = {"wte.weight": (V, d), "wpe.weight": (P, d)}
    for i in range(L):
        p = f"h.{i}."
        shapes.update({
            p + "ln_1.weight": (d,), p + "attn.c_attn.weight": (d, 3 * d), p + "attn.c_proj.weight": (d, d),
            p + "ln_2.weight": (d,), p + "mlp.c_fc.weight": (d, 4 * d), p + "mlp.c_proj.weight": (4 * d, d),
        })
    shapes["ln_f.weight"] = (d,)
    return {k: (rng.standard_normal(s) * 0.02).astype(np.float32) for k, s in shapes.items()}


def _save_safetensors(path, tensors, dtype="F16"):
    header, blobs, off = {}, [], 0
    for k, a in tensors.items():
        if dtype == "BF16":
            b = (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        elif dtype == "I8":
            b = a.astype(np.int8).tobytes()
        elif dtype == "F32":
            b = a.astype(np.float32).tobytes()
        else:
            b = a.astype(np.float16).tobytes()
        header[k] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


@pytest.fixture
def st_model(tmp_path):
    ts = _gpt2()
    path = tmp_path / "model.safetensors"
    _save_safetensors(path, ts)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 3}))
    return path, ts


def test_safetensors_layout(st_model):
    path, ts = st_model
    m = open_model(str(path))
    assert m.format == "safetensors"
    assert {t.name for t in m.tensors} == set(ts)
    assert sum(t.params for t in m.tensors) == sum(a.size for a in ts.values())
    t = next(t for t in m.tensors if t.name == "h.0.mlp.c_fc.weight")
    assert t.shape == (64, 256) and t.dtype == "F16"
    np.testing.assert_allclose(t.values(), ts[t.name].reshape(-1), atol=1e-3)
    assert m.metadata["config"]["model_type"] == "gpt2"


def test_bf16_values(tmp_path):
    a = np.array([[1.0, -2.5], [0.15625, 3e-3]], dtype=np.float32)
    p = tmp_path / "x.safetensors"
    _save_safetensors(p, {"w": a}, "BF16")
    t = open_model(str(p)).tensors[0]
    np.testing.assert_allclose(t.values(), a.reshape(-1), rtol=1e-2)


def test_report_architecture_and_weights(st_model):
    path, ts = st_model
    r = inspect(open_model(str(path)), bench_weights=40_000, repeat=2)
    a = r["architecture"]
    assert a["total_layers"] == 3 and a["layer_stack"] == "h" and a["layers_uniform"]
    assert a["total_params"] == sum(x.size for x in ts.values())
    assert set(a["by_category"]) == {"embedding", "attention", "mlp", "norm"}
    assert a["largest_tensors"][0]["name"] == "wte.weight"
    w = r["weights"]
    allv = np.concatenate([x.reshape(-1) for x in ts.values()]).astype(np.float16).astype(np.float32)
    assert w["weights"] == a["total_params"] and w["source"]["all"]
    assert w["max"] == pytest.approx(float(allv.max())) and w["min"] == pytest.approx(float(allv.min()))
    assert sum(w["histogram_sigma"].values()) == allv.size
    s = r["storage"]
    f16 = s["by_storage_type"]["F16"]
    assert f16["weights"] == a["total_params"] and f16["bits_per_weight"] == 16.0
    assert f16["decoder_metadata_bytes"] == 0
    assert s["saving_pct_vs_fp32"] == pytest.approx(50.0)
    d = r["decode"]
    (row,) = d["by_storage_type"]
    assert row["storage_type"] == "F16" and row["weights"] == 40_000
    assert row["million_weights_per_second"] > 0 and row["projected_decode_s_for_all"] > 0
    assert len(row["scaling"]["points"]) == 4
    assert d["weights_covered"] == a["total_params"]
    # Nothing about codecs the model does not use.
    text = json.dumps(r).lower()
    for word in ("huffman", "bitmap", "zlib", "entropy"):
        assert word not in text


def test_full_decode_measured(st_model):
    path, _ = st_model
    r = inspect(open_model(str(path)), bench_weights=10_000, repeat=1, full=True)
    m = r["decode"]["measured_total"]
    assert m["decode_s"] > 0 and m["by_storage_type"][0]["weights"] == r["architecture"]["total_params"]


def test_sampling(st_model):
    path, _ = st_model
    r = inspect(open_model(str(path)), sample=20_000, bench=False)
    src = r["weights"]["source"]
    assert not src["all"]
    assert 15_000 <= src["weights"] <= 40_000
    assert "decode" not in r


def test_fp8_decoders():
    from inspectai.model.formats import _f8_e4m3, _f8_e5m2

    e4 = _f8_e4m3(np.array([0x00, 0x38, 0xB8, 0x7E, 0x01], dtype=np.uint8))
    np.testing.assert_allclose(e4, [0.0, 1.0, -1.0, 448.0, 2.0 ** -9])
    e5 = _f8_e5m2(np.array([0x3C, 0xC0, 0x7B], dtype=np.uint8))
    np.testing.assert_allclose(e5, [1.0, -2.0, 57344.0])


def test_gptq_layout(tmp_path):
    p = tmp_path / "m.safetensors"
    tensors = {
        "model.layers.0.mlp.down_proj.qweight": np.zeros((16, 64), np.int32),
        "model.layers.0.mlp.down_proj.scales": np.ones((1, 64), np.float16),
        "model.layers.0.mlp.down_proj.qzeros": np.zeros((1, 8), np.int32),
        "model.layers.0.mlp.down_proj.g_idx": np.zeros(128, np.int32),
        "model.norm.weight": np.ones(64, np.float16),
    }
    header, blobs, off = {}, [], 0
    names = {np.dtype(np.int32): "I32", np.dtype(np.float16): "F16"}
    for k, a in tensors.items():
        b = a.tobytes()
        header[k] = {"dtype": names[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    p.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "gptq", "bits": 4,
                                                                               "group_size": 128}}))
    m = open_model(str(p))
    q = next(t for t in m.tensors if t.name.endswith("qweight"))
    assert q.params == 16 * 64 * 8 and q.decode is None
    r = inspect(m, bench=False)
    s = r["storage"]
    assert s["quant_metadata_tensors"]["tensors"] == 3
    assert s["quantization_config"]["bits"] == 4
    assert r["architecture"]["total_params"] == 16 * 64 * 8 + 64
    assert "packed 4-bit" in s["by_storage_type"]["I32"]["not_decoded"]


def test_q8_0_gguf(tmp_path):
    gguf = pytest.importorskip("gguf")
    from gguf import quants

    ts = _gpt2(L=2)
    path = tmp_path / "m.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(2)
    for k, a in ts.items():
        name = k.replace("h.", "blk.")
        if a.ndim == 2:
            w.add_tensor(name, quants.quantize(a, gguf.GGMLQuantizationType.Q8_0),
                         raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    m = open_model(str(path))
    assert m.format == "gguf" and m.metadata["general.architecture"] == "llama"
    t = next(t for t in m.tensors if t.name == "blk.1.mlp.c_fc.weight")
    assert t.dtype == "Q8_0" and t.shape == (64, 256) and t.nbytes == 64 * 256 // 32 * 34
    np.testing.assert_allclose(t.values(), ts["h.1.mlp.c_fc.weight"].reshape(-1), atol=2e-3)
    reader = gguf.GGUFReader(str(path))
    ref = next(x for x in reader.tensors if x.name == t.name)
    assert int(ref.n_bytes) == t.nbytes
    # Our Q8_0 decoder gives the same values as the gguf package's.
    raw = t.read_raw(None)
    np.testing.assert_array_equal(t.decode(raw), quants.dequantize(np.asarray(raw).reshape(1, -1),
                                                                    gguf.GGMLQuantizationType.Q8_0).reshape(-1))
    r = inspect(m, bench_weights=20_000, repeat=2)
    assert r["architecture"]["total_layers"] == 2
    assert r["architecture"]["config"]["block_count"] == 2
    q8 = r["storage"]["by_storage_type"]["Q8_0"]
    assert q8["bits_per_weight"] == 8.5 and q8["code_bits_per_weight"] == 8
    assert q8["decoder_metadata_bytes"] == q8["weights"] // 32 * 2
    assert {x["storage_type"] for x in r["decode"]["by_storage_type"]} == {"Q8_0", "F32"}


def test_q4_0_matches_gguf():
    gguf = pytest.importorskip("gguf")
    from gguf import quants
    from inspectai.model.formats import _q4_0

    a = (np.random.default_rng(3).standard_normal((8, 256)) * 0.05).astype(np.float32)
    raw = quants.quantize(a, gguf.GGMLQuantizationType.Q4_0)
    ref = quants.dequantize(raw, gguf.GGMLQuantizationType.Q4_0).reshape(-1)
    np.testing.assert_array_equal(_q4_0(raw.reshape(-1)), ref)


def test_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(1)
    inits, nodes, prev = [], [], "x"
    for i in range(2):
        inits.append(numpy_helper.from_array((rng.standard_normal((16, 16)) * 0.1).astype(np.float32),
                                             f"layers.{i}.fc.weight"))
        nodes.append(helper.make_node("MatMul", [prev, f"layers.{i}.fc.weight"], [f"m{i}"]))
        prev = f"m{i}"
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])],
                          [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [1, 16])], inits)
    p = tmp_path / "m.onnx"
    onnx.save(helper.make_model(g), str(p))
    r = inspect(open_model(str(p)), bench=False)
    assert r["architecture"]["total_params"] == 512
    assert r["architecture"]["config"]["top_ops"] == {"MatMul": 2}
    assert r["architecture"]["by_category"]["mlp"]["params"] == 512


def test_numpy_and_folder(tmp_path, st_model):
    np.savez(tmp_path / "w.npz", a=np.ones((4, 4), np.float32), b=np.arange(8, dtype=np.int8))
    m = open_model(str(tmp_path / "w.npz"))
    assert {t.name: t.params for t in m.tensors} == {"a": 16, "b": 8}
    path, _ = st_model
    folder = open_model(str(path.parent))
    assert folder.format == "safetensors" and folder.metadata["config"]["n_layer"] == 3


def test_plugin_codec(st_model, tmp_path):
    path, _ = st_model
    plug = tmp_path / "plug.py"
    plug.write_text(
        "import numpy as np\nname='identity plug'\n"
        "def encode(x): return x.tobytes()\n"
        "def decode(data, n): return np.frombuffer(data, np.float32)\n"
        "def metadata_bytes(): return 3\n"
    )
    broken = tmp_path / "broken.py"
    broken.write_text("def encode(x): return b''\ndef decode(data, n): raise RuntimeError('nope')\n")
    r = inspect(open_model(str(path)), bench_weights=40_000, repeat=2, codec_files=[str(plug), str(broken)])
    p = r["plugins"]
    assert p["storage_type"] == "F16" and p["input"] == "decoded float32 values"
    by = {c["codec"]: c for c in p["codecs"]}
    ok = by["identity plug"]
    assert ok["exact"] and ok["decoder_metadata_bytes"] == 3 and ok["bits_per_weight"] == 32.0
    assert ok["saving_pct_vs_model_storage"] == pytest.approx(-100.0)
    assert "RuntimeError" in by["broken"]["error"]


def test_example_codec(st_model):
    import os
    path, _ = st_model
    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "models", "my_codec.py")
    r = inspect(open_model(str(path)), bench=False, bench_weights=40_000, repeat=1, codec_files=[ex])
    assert r["plugins"]["codecs"][0]["exact"]


def test_category_names():
    assert category("model.layers.3.self_attn.q_proj.weight") == "attention"
    assert category("model.layers.3.mlp.down_proj.weight") == "mlp"
    assert category("model.layers.3.input_layernorm.weight") == "norm"
    assert category("blk.0.attn_norm.weight") == "norm"
    assert category("blk.0.attn_output.weight") == "attention"
    assert category("output.weight") == "head"
    assert category("lm_head.weight") == "head"
    assert category("model.embed_tokens.weight") == "embedding"


def test_cli(st_model, tmp_path):
    path, _ = st_model
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(path), "--json",
                          "--bench-weights", "20000", "--repeat", "2"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert out.returncode == 0, out.stderr
    d = json.loads(out.stdout)
    assert d["architecture"]["total_layers"] == 3
    save = tmp_path / "r.json"
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(path), "--bench-weights", "40000",
                          "--repeat", "1", "--save", str(save)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env={"COLUMNS": "120", **__import__("os").environ})
    assert out.returncode == 0, out.stderr
    for heading in ("Model", "Machine", "Storage", "Architecture", "Weights", "Per layer", "Largest tensors",
                    "Decoding speed", "Total weights decoding time"):
        assert heading in out.stdout
    assert json.loads(save.read_text())["storage"]["file_bytes"] > 0
    bad = tmp_path / "x.txt"
    bad.write_text("hello")
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(bad)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert out.returncode == 2 and "unknown model format" in out.stderr


def test_missing_path_message(tmp_path):
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(tmp_path / "nope")],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert out.returncode == 2
    assert "PATH must point to a model you have" in out.stderr and ".safetensors" in out.stderr


def test_missing_codec_message(st_model):
    path, _ = st_model
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(path), "--codec", "my_codec.py"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert out.returncode == 2 and "examples/models/my_codec.py" in out.stderr


def test_hub_id(tmp_path, monkeypatch, st_model):
    hub = pytest.importorskip("huggingface_hub")
    path, _ = st_model
    calls = {}

    def fake(repo_id, allow_patterns):
        calls["id"], calls["patterns"] = repo_id, allow_patterns
        return str(path.parent)

    monkeypatch.setattr(hub, "snapshot_download", fake)
    monkeypatch.chdir(tmp_path / "..")
    m = open_model("some-org/tiny-gpt2")
    assert calls["id"] == "some-org/tiny-gpt2" and "*.safetensors" in calls["patterns"]
    assert m.format == "safetensors" and m.metadata["config"]["model_type"] == "gpt2"


def test_buffers_are_labelled_not_dropped(tmp_path):
    ts = _gpt2(L=2, d=64)
    learned = sum(a.size for a in ts.values())
    mask = np.tril(np.ones((32, 32), np.float32)).reshape(1, 1, 32, 32)
    for i in range(2):
        ts[f"h.{i}.attn.bias"] = mask  # GPT-2 stores its causal mask under this name
    ts["h.0.attn.masked_bias"] = np.array(-1e4, np.float32)
    p = tmp_path / "model.safetensors"
    _save_safetensors(p, ts, "F32")
    m = open_model(str(p))
    kinds = {t.name: t.kind for t in m.tensors if t.role == "buffer"}
    assert kinds == {"h.0.attn.bias": "attention mask", "h.1.attn.bias": "attention mask",
                     "h.0.attn.masked_bias": "attention mask fill value"}
    r = inspect(m, bench_weights=20_000, repeat=1)
    a = r["architecture"]
    assert a["total_params"] == learned
    assert a["buffer_values"] == 2 * 32 * 32 + 1
    assert a["total_stored_values"] == learned + 2 * 32 * 32 + 1
    assert a["buffers"]["attention mask"]["tensors"] == 2
    assert a["layers"][0]["buffers"] == 32 * 32 + 1
    assert r["storage"]["buffer_bytes"] == (2 * 32 * 32 + 1) * 4
    assert r["weights"]["weights"] == learned  # stats cover learned weights only
    # A real 1-D bias stays a learned parameter.
    assert next(t for t in m.tensors if t.name == "h.0.ln_1.weight").role == "weights"


def test_mask_detected_by_values(tmp_path):
    ts = {"layers.0.weight": np.ones((8, 8), np.float32) * 0.5,
          "layers.0.tri": np.tril(np.ones((64, 64), np.float32))}
    p = tmp_path / "m.safetensors"
    _save_safetensors(p, ts, "F32")
    m = open_model(str(p))
    roles = {t.name: (t.role, t.kind) for t in m.tensors}
    assert roles["layers.0.tri"] == ("buffer", "attention mask")
    assert roles["layers.0.weight"][0] == "weights"


def test_fp16_range_warns_when_sampled(st_model, tmp_path):
    path, _ = st_model
    p = tmp_path / "f32.safetensors"
    _save_safetensors(p, _gpt2(), "F32")
    r = inspect(open_model(str(p)), sample=10_000, bench=False)
    hit = [i for i in r["insights"] if "FP16's range" in i["text"]]
    assert hit and hit[0]["level"] == "warn" and "--full" in hit[0]["text"]
    r = inspect(open_model(str(p)), full=True, bench=False)
    hit = [i for i in r["insights"] if "FP16's range" in i["text"]]
    assert hit and hit[0]["level"] == "info" and "all" in hit[0]["text"]


def test_no_warnings_flag(tmp_path):
    p = tmp_path / "f32.safetensors"
    _save_safetensors(p, _gpt2(), "F32")
    base = [sys.executable, "-m", "inspectai", "model", str(p), "--sample", "10000", "--no-bench", "--json"]
    with_w = json.loads(subprocess.run(base, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout)
    assert any(i["level"] == "warn" for i in with_w["insights"])
    out = subprocess.run(base + ["--no-warnings"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    d = json.loads(out.stdout)
    assert all(i["level"] != "warn" for i in d["insights"]) and d["warnings_hidden"] >= 1
    out = subprocess.run(base[:-1] + ["--no-warnings"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**__import__("os").environ, "COLUMNS": "150"})
    assert "warning(s) hidden by --no-warnings" in out.stdout and "Run with --full" not in out.stdout
