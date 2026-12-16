import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from inspectai.model import open_model, inspect
from inspectai.model import codecs as C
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
    np.testing.assert_allclose(t.loader(), ts[t.name].reshape(-1), atol=1e-3)
    assert m.metadata["config"]["model_type"] == "gpt2"


def test_bf16_values(tmp_path):
    a = np.array([[1.0, -2.5], [0.15625, 3e-3]], dtype=np.float32)
    p = tmp_path / "x.safetensors"
    _save_safetensors(p, {"w": a}, "BF16")
    t = open_model(str(p)).tensors[0]
    np.testing.assert_allclose(t.loader(), a.reshape(-1), rtol=1e-2)


def test_report_architecture_and_weights(st_model):
    path, ts = st_model
    r = inspect(open_model(str(path)), bench_weights=40_000, repeat=2)
    a = r["architecture"]
    assert a["total_layers"] == 3 and a["layer_stack"] == "h" and a["layers_uniform"]
    assert a["total_params"] == sum(x.size for x in ts.values())
    assert set(a["by_category"]) == {"embedding", "attention", "mlp", "norm"}
    assert a["largest_tensors"][0]["name"] == "wte.weight"
    w = r["weights"]
    assert w["weights"] == a["total_params"] and w["source"]["full"]
    hp = w["huffman"]
    assert w["entropy_bits_per_weight"] <= hp["bits_per_weight"] <= w["entropy_bits_per_weight"] + 1
    assert hp["max_code_length"] <= 15
    s = r["storage"]
    assert s["by_dtype"]["F16"]["params"] == a["total_params"]
    assert 16 < s["bits_per_param_on_disk"] < 17
    d = r["decode"]
    assert d["weights"] == 40_000
    names = [c["codec"] for c in d["codecs"]]
    assert "int4/int8 bitmap" in names and "zlib -6" in names
    for c in d["codecs"]:
        assert c["exact"], c
        assert c["million_weights_per_second"] > 0
        assert c["projected_full_model_decode_s"] > 0
    bitmap = next(c for c in d["codecs"] if c["codec"] == "int4/int8 bitmap")
    assert bitmap["decoder_metadata_bytes"] == 12
    assert len(bitmap["scaling"]["points"]) == 4
    json.dumps(r)  # the whole report is JSON-ready


def test_sampling(st_model):
    path, _ = st_model
    r = inspect(open_model(str(path)), sample=20_000, bench=False)
    src = r["weights"]["source"]
    assert not src["full"]
    assert 15_000 <= src["sampled_weights"] <= 40_000
    assert "decode" not in r


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 1001, 65_537])
def test_bitmap_roundtrip(n):
    rng = np.random.default_rng(n)
    q = rng.integers(-128, 128, size=n).astype(np.int8)
    q[: n // 2] = np.clip(q[: n // 2], -8, 7)
    c = C.BitmapCodec()
    data = c.encode(q)
    assert np.array_equal(c.decode(data, n), q)
    proj = C.bitmap_projection(C.histogram_int8(q)) if n else {}
    if n:
        assert proj["predicted_packed_bytes"] == len(data)


def test_huffman_limit_and_kraft():
    hist = np.zeros(256, dtype=np.int64)
    hist[:40] = [2 ** min(i, 40) for i in range(40)]  # very skewed: unlimited codes get long
    lengths = C.limited_huffman_lengths(hist, 15)
    assert max(lengths.values()) <= 15
    assert sum(2.0 ** -l for l in lengths.values()) <= 1.0 + 1e-12
    assert max(C.huffman_lengths(hist).values()) > 15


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
    np.testing.assert_allclose(t.loader(), ts["h.1.mlp.c_fc.weight"].reshape(-1), atol=2e-3)
    reader = gguf.GGUFReader(str(path))
    ref = next(x for x in reader.tensors if x.name == t.name)
    assert int(ref.n_bytes) == t.nbytes
    r = inspect(m, bench_weights=20_000, repeat=2)
    assert r["architecture"]["total_layers"] == 2
    assert r["weights"]["source"]["native_int8_weights"] > 0
    assert r["architecture"]["config"]["block_count"] == 2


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
        "def encode(q): return q.tobytes()\n"
        "def decode(data, n): return np.frombuffer(data, np.int8)\n"
        "def metadata_bytes(): return 3\n"
    )
    broken = tmp_path / "broken.py"
    broken.write_text("def encode(q): return b''\ndef decode(data, n): raise RuntimeError('nope')\n")
    r = inspect(open_model(str(path)), bench_weights=20_000, repeat=2, codec_files=[str(plug), str(broken)])
    by = {c["codec"]: c for c in r["decode"]["codecs"]}
    assert by["identity plug"]["exact"] and by["identity plug"]["decoder_metadata_bytes"] == 3
    assert "RuntimeError" in by["broken"]["error"]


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
                          "--bench-weights", "20000", "--repeat", "2"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    d = json.loads(out.stdout)
    assert d["architecture"]["total_layers"] == 3
    save = tmp_path / "r.json"
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(path), "--no-bench", "--save", str(save)],
                         capture_output=True, text=True, timeout=120, env={"COLUMNS": "120", **__import__("os").environ})
    assert out.returncode == 0, out.stderr
    for heading in ("Model", "Machine", "Storage", "Architecture", "Weights", "Per layer", "Largest tensors"):
        assert heading in out.stdout
    assert json.loads(save.read_text())["storage"]["file_bytes"] > 0
    bad = tmp_path / "x.txt"
    bad.write_text("hello")
    out = subprocess.run([sys.executable, "-m", "inspectai", "model", str(bad)], capture_output=True, text=True)
    assert out.returncode == 2 and "unknown model format" in out.stderr
