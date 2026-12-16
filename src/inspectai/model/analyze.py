"""Turn a Model into one structured report (a plain dict, ready for JSON)."""

from __future__ import annotations

import os
import platform
import re
import time
from collections import OrderedDict, defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import codecs as C
from .formats import Model, Tensor

Progress = Optional[Callable[[str], None]]

# ---------------------------------------------------------------------- machine


def machine_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "machine": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        info["physical_cores"] = psutil.cpu_count(logical=False)
    except Exception:
        pass
    try:
        from ..metrics import GpuReader

        gpus = GpuReader().read()
        if gpus:
            info["gpus"] = [g.get("name") for g in gpus]
    except Exception:
        pass
    return info


# ------------------------------------------------------------------ architecture

_LAYER_RE = re.compile(r"^(.*?)[._](\d+)[._]")
_CATEGORIES = [
    ("embedding", ("embed", "wte", "wpe", "token_embd", "tok_embeddings", "position_embd", "word_embeddings",
                   "position_embeddings", "token_type_embeddings", "shared.weight")),
    ("norm", ("norm", "ln_", ".ln", "layernorm", "layer_norm", "rms")),
    ("attention", ("attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value",
                   "qkv", "self_attn", ".wq", ".wk", ".wv", ".wo")),
    ("mlp", ("mlp", "ffn", "feed_forward", "fc1", "fc2", ".fc.", "gate_proj", "up_proj", "down_proj", "c_fc",
             ".w1", ".w2", ".w3", "intermediate", "experts", "moe")),
    ("head", ("lm_head", "classifier", "pooler", "score.weight", "head.")),
]


def category(name: str) -> str:
    low = name.lower()
    if low in ("output.weight", "output.bias"):
        return "head"
    for cat, keys in _CATEGORIES:
        if any(k in low for k in keys):
            return cat
    return "other"


def _layer_of(name: str) -> Tuple[Optional[str], Optional[int]]:
    m = _LAYER_RE.match(name)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def _human_arch(meta: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cfg = meta.get("config") or {}
    if cfg:
        keys = ["model_type", "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "intermediate_size", "vocab_size", "max_position_embeddings",
                "torch_dtype", "n_embd", "n_layer", "n_head", "n_positions", "num_experts",
                "num_local_experts", "num_experts_per_tok", "quantization_config"]
        for k in keys:
            if k in cfg:
                out[k] = cfg[k]
    if fmt == "gguf":
        arch = meta.get("general.architecture")
        if arch:
            out["architecture"] = arch
            for k, v in meta.items():
                if k.startswith(arch + "."):
                    short = k[len(arch) + 1:]
                    if isinstance(v, (int, float, str)):
                        out[short] = v
        for k in ("general.name", "general.file_type", "general.quantization_version", "general.size_label"):
            if k in meta:
                out[k.split(".", 1)[1]] = meta[k]
    if fmt == "onnx":
        for k in ("producer", "opset", "nodes", "graph", "inputs", "outputs"):
            if meta.get(k) not in (None, "", []):
                out[k] = meta[k]
        ops = meta.get("ops") or {}
        out["top_ops"] = dict(list(ops.items())[:12])
    return out


def architecture(model: Model, top: int = 15) -> Dict[str, Any]:
    tensors = model.tensors
    total = sum(t.params for t in tensors) or 1
    # The repeated block is the prefix whose numbered children hold the most parameters.
    by_prefix: Dict[str, int] = defaultdict(int)
    for t in tensors:
        prefix, idx = _layer_of(t.name)
        if prefix is not None:
            by_prefix[prefix] += t.params
    stack = max(by_prefix, key=by_prefix.get) if by_prefix else None

    layers: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    outside: Dict[str, int] = defaultdict(int)
    cats: Dict[str, int] = defaultdict(int)
    for t in tensors:
        cat = category(t.name)
        cats[cat] += t.params
        prefix, idx = _layer_of(t.name)
        if stack is not None and prefix == stack:
            layers[idx][cat] += t.params
            layers[idx]["total"] += t.params
            layers[idx]["tensors"] += 1
        else:
            outside[cat] += t.params

    layer_rows = []
    for idx in sorted(layers):
        row = dict(layers[idx])
        row = {"layer": idx, "params": row.pop("total", 0), "tensors": row.pop("tensors", 0), **row}
        row["pct"] = 100.0 * row["params"] / total
        layer_rows.append(row)
    in_layers = sum(r["params"] for r in layer_rows)
    uniform = len({r["params"] for r in layer_rows}) <= 1

    biggest = sorted(tensors, key=lambda t: -t.params)[:top]
    shapes: Dict[str, int] = defaultdict(int)
    for t in tensors:
        shapes[" x ".join(str(d) for d in t.shape) or "scalar"] += 1

    where = sorted(((k, v) for k, v in cats.items()), key=lambda kv: -kv[1])
    summary = []
    if layer_rows:
        summary.append(f"{100.0 * in_layers / total:.1f}% of parameters are in the {len(layer_rows)} "
                       f"repeated layers ({stack}.N)" + (", each the same size" if uniform else ""))
    for k, v in where[:3]:
        summary.append(f"{k}: {100.0 * v / total:.1f}%")
    return {
        "total_params": sum(t.params for t in tensors),
        "total_tensors": len(tensors),
        "total_layers": len(layer_rows),
        "layer_stack": stack,
        "params_in_layers": in_layers,
        "params_outside_layers": dict(sorted(outside.items(), key=lambda kv: -kv[1])),
        "by_category": OrderedDict((k, {"params": v, "pct": 100.0 * v / total}) for k, v in where),
        "layers": layer_rows,
        "layers_uniform": uniform,
        "largest_tensors": [
            {"name": t.name, "shape": list(t.shape), "dtype": t.dtype, "params": t.params,
             "pct": 100.0 * t.params / total, "category": category(t.name)}
            for t in biggest
        ],
        "shape_counts": dict(sorted(shapes.items(), key=lambda kv: -kv[1])[:20]),
        "summary": summary,
        "config": _human_arch(model.metadata, model.format),
    }


# ----------------------------------------------------------------------- storage


def storage(model: Model) -> Dict[str, Any]:
    files = [{"file": os.path.relpath(f, model.path) if os.path.isdir(model.path) else os.path.basename(f),
              "bytes": os.path.getsize(f)} for f in model.files]
    file_bytes = sum(f["bytes"] for f in files)
    tensor_bytes = sum(t.nbytes for t in model.tensors)
    params = sum(t.params for t in model.tensors)
    by_dtype: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes": 0})
    for t in model.tensors:
        d = by_dtype[t.dtype]
        d["tensors"] += 1
        d["params"] += t.params
        d["bytes"] += t.nbytes
    return {
        "files": files,
        "file_bytes": file_bytes,
        "tensor_bytes": tensor_bytes,
        "header_and_other_bytes": max(0, file_bytes - tensor_bytes),
        "bits_per_param_on_disk": file_bytes * 8 / params if params else 0.0,
        "by_dtype": dict(sorted(by_dtype.items(), key=lambda kv: -kv[1]["bytes"])),
        "size_at": {
            "fp32": params * 4, "fp16/bf16": params * 2, "int8": params, "int4": (params + 1) // 2,
        },
    }


# ----------------------------------------------------------------------- weights


def _to_int8(values: np.ndarray, scale: Optional[float] = None) -> Tuple[np.ndarray, float]:
    if values.dtype == np.int8:
        return np.asarray(values), 1.0
    v = np.asarray(values, dtype=np.float32)
    if scale is None:
        m = float(np.max(np.abs(v))) if v.size else 0.0
        scale = m / 127.0 if m > 0 else 1.0
    q = np.clip(np.rint(v / scale), -127, 127).astype(np.int8)
    return q, scale


def _codes(t: Tensor) -> Optional[Tuple[np.ndarray, bool]]:
    """Int8 codes for a whole tensor; True when stored as int8 already."""
    if t.int8_loader is not None:
        return np.asarray(t.int8_loader()).reshape(-1), True
    if t.loader is None:
        return None
    return _to_int8(np.asarray(t.loader()).reshape(-1))[0], False


def _decodable(model: Model) -> List[Tensor]:
    return [t for t in model.tensors if (t.loader or t.int8_loader) and t.params > 0
            and not t.dtype.upper().startswith(("I64", "INT64", "BOOL", "U"))]


def collect_sample(model: Model, sample: int, full: bool, progress: Progress = None
                   ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """INT8 codes spread over every decodable tensor (or all of them with full)."""
    tensors = _decodable(model)
    total = sum(t.params for t in tensors)
    info: Dict[str, Any] = {"decodable_params": total,
                            "skipped_tensors": len(model.tensors) - len(tensors)}
    if not tensors:
        return np.zeros(0, np.int8), info
    parts = []
    native = 0
    t0 = time.perf_counter()
    for i, t in enumerate(tensors):
        if progress and i % 25 == 0:
            progress(f"reading weights {i + 1}/{len(tensors)}")
        if full or total <= sample:
            got = _codes(t)
            if got is None:
                continue
            q, is_native = got
        else:
            want = max(1, int(round(sample * t.params / total)))
            if t.int8_loader is not None:
                src, is_native = t.int8_loader(), True
            else:
                src, is_native = t.loader(), False
            src = np.asarray(src).reshape(-1) if not isinstance(src, np.memmap) else src.reshape(-1)
            chunk = 4096
            n_chunks = max(1, min(want // chunk + 1, src.size // chunk or 1))
            starts = np.linspace(0, max(0, src.size - chunk), n_chunks).astype(np.int64)
            picked = np.concatenate([np.asarray(src[s:s + chunk]) for s in starts])[:max(want, 1)]
            q = picked if is_native else _to_int8(picked)[0]
        native += q.size if is_native else 0
        parts.append(np.asarray(q, dtype=np.int8))
    codes = np.concatenate(parts) if parts else np.zeros(0, np.int8)
    info.update({
        "sampled_weights": int(codes.size),
        "full": bool(full or total <= sample),
        "native_int8_weights": native,
        "read_seconds": time.perf_counter() - t0,
        "quantization": ("stored int8 codes used as they are" if native == codes.size else
                         "symmetric per-tensor int8 (scale = max|w| / 127)" +
                         ("" if full or total <= sample else ", scale estimated from the sample")),
    })
    return codes, info


def bench_stream(model: Model, n: int) -> np.ndarray:
    """The first n weights in checkpoint order, as int8 codes (real ordering, not a sample)."""
    parts, have = [], 0
    for t in _decodable(model):
        if have >= n:
            break
        if t.int8_loader is not None:
            q = np.asarray(t.int8_loader()).reshape(-1)[: n - have]
        else:
            src = t.loader()
            whole = np.asarray(src).reshape(-1)
            _, scale = _to_int8(whole[: min(whole.size, 4_000_000)])
            q = _to_int8(whole[: n - have], scale)[0]
        parts.append(np.asarray(q, dtype=np.int8))
        have += q.size
    return np.concatenate(parts) if parts else np.zeros(0, np.int8)


def weight_stats(codes: np.ndarray) -> Dict[str, Any]:
    if codes.size == 0:
        return {}
    hist = C.histogram_int8(codes)
    total = int(hist.sum())
    vals = np.arange(-128, 128)
    mean = float((hist * vals).sum() / total)
    std = float(np.sqrt((hist * (vals - mean) ** 2).sum() / total))
    h = C.entropy_bits(hist)
    return {
        "weights": total,
        "histogram": {str(v): int(c) for v, c in zip(vals, hist) if c},
        "zero_fraction": float(hist[128] / total),
        "mean_code": mean,
        "std_code": std,
        "unique_values": int((hist > 0).sum()),
        "entropy_bits_per_weight": h,
        "entropy_saving_pct_vs_int8": 100.0 * (1 - h / 8),
        "huffman": C.huffman_projection(hist),
        "bitmap_int4_int8": C.bitmap_projection(hist),
    }


# --------------------------------------------------------------------- top level


def inspect(model: Model, *, sample: int = 20_000_000, full: bool = False, bench_weights: int = 1_000_000,
            repeat: int = 7, bench: bool = True, codec_files: Optional[List[str]] = None,
            top: int = 15, progress: Progress = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "model": {"path": model.path, "format": model.format, "files": len(model.files), "notes": model.notes},
        "machine": machine_info(),
    }
    if progress:
        progress("reading the model layout")
    report["storage"] = storage(model)
    report["architecture"] = architecture(model, top)
    params = report["architecture"]["total_params"]

    codes, sample_info = collect_sample(model, sample, full, progress)
    stats = weight_stats(codes)
    stats["source"] = sample_info
    report["weights"] = stats

    if stats:
        hp, bp = stats["huffman"], stats["bitmap_int4_int8"]
        report["storage"]["projected"] = {
            "int8_bytes": params,
            "entropy_bound_bytes": int(params * stats["entropy_bits_per_weight"] / 8),
            "huffman_bytes": int(params * hp["bits_per_weight"] / 8) + hp["codebook_bytes"],
            "bitmap_int4_int8_bytes": int(params * bp["predicted_bits_per_weight"] / 8),
        }

    if bench and stats:
        if progress:
            progress("benchmarking decoders")
        stream = bench_stream(model, bench_weights)
        cs: List[C.Codec] = C.builtin_codecs()
        for f in codec_files or []:
            cs.append(C.load_codec_file(f))
        results = []
        for codec in cs:
            if progress:
                progress(f"benchmarking {codec.name}")
            results.append(C.benchmark(codec, stream, repeat=repeat, total_weights=params))
        report["decode"] = {
            "weights": int(stream.size),
            "source": "first weights of the checkpoint in file order, as int8 codes",
            "repeat": repeat,
            "codecs": results,
        }
    report["seconds"] = time.perf_counter() - t0
    return report
