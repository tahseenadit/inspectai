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
from .formats import GGML_BUILTIN_CODEBOOKS, GGML_CODE_BITS, GGML_DESCRIPTIONS, Model, Tensor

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
                "torch_dtype", "dtype", "n_embd", "n_layer", "n_head", "n_positions", "num_experts",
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
    tensors = [t for t in model.tensors if t.role == "weights"]
    buffers = [t for t in model.tensors if t.role == "buffer"]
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

    for t in buffers:
        prefix, idx = _layer_of(t.name)
        if stack is not None and prefix == stack and idx in layers:
            layers[idx]["buffers"] += t.params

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
    buf_groups: Dict[str, Dict[str, Any]] = OrderedDict()
    for t in buffers:
        g = buf_groups.setdefault(t.kind, {"tensors": 0, "values": 0, "bytes": 0, "dtypes": set(), "shapes": set(),
                                           "examples": []})
        g["tensors"] += 1
        g["values"] += t.params
        g["bytes"] += t.nbytes
        g["dtypes"].add(t.dtype)
        g["shapes"].add(" x ".join(map(str, t.shape)) or "scalar")
        if len(g["examples"]) < 3:
            g["examples"].append(t.name)
    for g in buf_groups.values():
        g["dtypes"] = sorted(g["dtypes"])
        g["shapes"] = sorted(g["shapes"])[:4]
    buffer_values = sum(t.params for t in buffers)
    return {
        "total_params": sum(t.params for t in tensors),
        "buffer_values": buffer_values,
        "total_stored_values": sum(t.params for t in tensors) + buffer_values,
        "buffers": buf_groups,
        "total_tensors": len(tensors),
        "total_buffer_tensors": len(buffers),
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

_FLOAT_BITS = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16, "FLOAT": 32, "FLOAT16": 16, "BFLOAT16": 16,
               "DOUBLE": 64, "float32": 32, "float16": 16, "bfloat16": 16, "float64": 64,
               "F8_E4M3": 8, "F8_E5M2": 8, "FLOAT8E4M3FN": 8, "FLOAT8E5M2": 8}
_DESCRIPTIONS = {
    "F32": "32-bit float", "F16": "16-bit float (IEEE half)", "BF16": "bfloat16 (8-bit exponent, 7-bit mantissa)",
    "F8_E4M3": "8-bit float, 4-bit exponent, 3-bit mantissa", "F8_E5M2": "8-bit float, 5-bit exponent, 2-bit mantissa",
    "I8": "8-bit integers", "I32": "32-bit integers", "FLOAT": "32-bit float", "FLOAT16": "16-bit float",
    "INT8": "8-bit integers", "UINT8": "8-bit unsigned integers",
}


def _storage_type_row(dtype: str, ts: List[Tensor]) -> Dict[str, Any]:
    params = sum(t.params for t in ts)
    nbytes = sum(t.nbytes for t in ts)
    row: Dict[str, Any] = {
        "description": GGML_DESCRIPTIONS.get(dtype) or _DESCRIPTIONS.get(dtype, ""),
        "tensors": len(ts),
        "weights": params,
        "bytes": nbytes,
        "bits_per_weight": nbytes * 8 / params if params else 0.0,
    }
    code_bits = GGML_CODE_BITS.get(dtype)
    if code_bits is not None:
        code_bytes = params * code_bits // 8
        row["code_bits_per_weight"] = code_bits
        row["decoder_metadata_bytes"] = nbytes - code_bytes
        row["decoder_metadata_bits_per_weight"] = (nbytes - code_bytes) * 8 / params if params else 0.0
    elif dtype in _FLOAT_BITS or ts[0].block == 1:
        row["decoder_metadata_bytes"] = 0
    if dtype in GGML_BUILTIN_CODEBOOKS:
        entries, size = GGML_BUILTIN_CODEBOOKS[dtype]
        row["codebook"] = {"entries": entries, "bytes": entries * size,
                           "where": "built into the decoder, not stored in the file"}
    if not ts[0].decode:
        row["not_decoded"] = ts[0].not_decoded_reason
    return row


def storage(model: Model) -> Dict[str, Any]:
    files = [{"file": os.path.relpath(f, model.path) if os.path.isdir(model.path) else os.path.basename(f),
              "bytes": os.path.getsize(f)} for f in model.files]
    file_bytes = sum(f["bytes"] for f in files)
    weights = [t for t in model.tensors if t.role == "weights"]
    meta_t = [t for t in model.tensors if t.role == "quant metadata"]
    buf_t = [t for t in model.tensors if t.role == "buffer"]
    buf_bytes = sum(t.nbytes for t in buf_t)
    params = sum(t.params for t in weights)
    groups: Dict[str, List[Tensor]] = defaultdict(list)
    for t in weights:
        groups[t.dtype].append(t)
    by_type = {k: _storage_type_row(k, v)
               for k, v in sorted(groups.items(), key=lambda kv: -sum(t.nbytes for t in kv[1]))}
    weight_bytes = sum(t.nbytes for t in weights)
    meta_bytes = sum(t.nbytes for t in meta_t)
    in_block_meta = sum(r.get("decoder_metadata_bytes", 0) for r in by_type.values())
    out: Dict[str, Any] = {
        "files": files,
        "file_bytes": file_bytes,
        "weight_bytes": weight_bytes,
        "buffer_bytes": buf_bytes,
        "header_and_other_bytes": max(0, file_bytes - weight_bytes - meta_bytes - buf_bytes),
        "bits_per_weight": (weight_bytes + meta_bytes) * 8 / params if params else 0.0,
        "by_storage_type": by_type,
        "decoder_metadata_bytes": in_block_meta + meta_bytes,
        "saving_pct_vs_fp32": 100.0 * (1 - (weight_bytes + meta_bytes) / (params * 4)) if params else 0.0,
        "saving_pct_vs_fp16": 100.0 * (1 - (weight_bytes + meta_bytes) / (params * 2)) if params else 0.0,
    }
    if meta_t:
        out["quant_metadata_tensors"] = {"tensors": len(meta_t), "bytes": meta_bytes,
                                         "examples": [t.name for t in meta_t[:4]]}
    qc = (model.metadata.get("config") or {}).get("quantization_config")
    if qc:
        out["quantization_config"] = qc
    return out


# ----------------------------------------------------------------------- weights


def _decodable(model: Model) -> List[Tensor]:
    return [t for t in model.tensors if t.role == "weights" and t.decode is not None
            and t.read_raw is not None and t.params > 0]


def _sample_tensor(t: Tensor, want: int, chunk: int = 4096) -> np.ndarray:
    """want values from t: runs of `chunk` consecutive values at evenly spaced places; small tensors are
    read whole and every k-th value is kept."""
    if t.params <= 4 * chunk:
        v = np.asarray(t.values()).reshape(-1)
        return v[np.linspace(0, v.size - 1, min(want, v.size)).astype(np.int64)]
    raw = t.read_raw(None)
    units = max(1, chunk // t.block)  # blocks (or elements) per chunk
    rows = raw.size // t.raw_per_block
    n_chunks = max(1, min(want // chunk + 1, rows // units or 1))
    starts = np.linspace(0, max(0, rows - units), n_chunks).astype(np.int64)
    pieces = [np.asarray(raw[s * t.raw_per_block:(s + units) * t.raw_per_block]) for s in starts]
    return np.asarray(t.decode(np.concatenate(pieces))).reshape(-1)[:want]


def weight_values(model: Model, sample: int, full: bool, progress: Progress = None
                  ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decoded values (the model's own decoder), sampled evenly from every decodable tensor."""
    tensors = _decodable(model)
    total = sum(t.params for t in tensors)
    all_weights = sum(t.params for t in model.tensors if t.role == "weights")
    info: Dict[str, Any] = {"decodable_weights": total, "not_decoded_weights": all_weights - total}
    if not tensors:
        return np.zeros(0, np.float32), info
    whole = full or total <= sample
    wants = [t.params if whole else max(1, int(round(sample * t.params / total))) for t in tensors]
    vals = np.empty(sum(wants), dtype=np.float32)  # one buffer: no second copy when joining tensors
    pos = 0
    t0 = time.perf_counter()
    for i, (t, want) in enumerate(zip(tensors, wants)):
        if progress and i % 25 == 0:
            progress(f"decoding weights {i + 1}/{len(tensors)}")
        part = np.asarray(t.values() if whole else _sample_tensor(t, want), dtype=np.float32).reshape(-1)
        vals[pos:pos + part.size] = part
        pos += part.size
    vals = vals[:pos]
    info.update({"weights": int(vals.size), "all": whole, "seconds": time.perf_counter() - t0})
    return vals, info


def value_stats(v: np.ndarray) -> Dict[str, Any]:
    """Statistics of the values. Sorts v in place (to count distinct values) to avoid copying it."""
    finite = np.isfinite(v)
    if not finite.all():
        v = v[finite]
    del finite
    if v.size == 0:
        return {}
    mean = float(v.mean(dtype=np.float64))
    std = float(v.std(dtype=np.float64))
    sig = [-np.inf, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf]
    if std > 0:
        counts, _ = np.histogram(v, bins=[mean + k * std for k in sig])
    else:
        counts = np.zeros(len(sig) - 1, dtype=np.int64)
        counts[len(counts) // 2] = v.size
    labels = ["< -6σ", "-6..-4σ", "-4..-3σ", "-3..-2σ", "-2..-1.5σ", "-1.5..-1σ", "-1..-0.5σ", "-0.5..0σ",
              "0..0.5σ", "0.5..1σ", "1..1.5σ", "1.5..2σ", "2..3σ", "3..4σ", "4..6σ", "> 6σ"]
    vmin, vmax = float(v.min()), float(v.max())
    zeros = int(np.count_nonzero(v == 0))
    v.sort()
    distinct = int(np.count_nonzero(v[1:] != v[:-1])) + 1
    return {
        "weights": int(v.size),
        "min": vmin, "max": vmax, "mean": mean, "std": std,
        "abs_max": max(abs(vmin), abs(vmax)),
        "zero_fraction": zeros / v.size,
        "outlier_fraction_6sigma": float((counts[0] + counts[-1]) / v.size),
        "distinct_values": distinct,
        "histogram_sigma": dict(zip(labels, (int(c) for c in counts))),
    }


# --------------------------------------------------------------------- top level


def inspect(model: Model, *, sample: int = 20_000_000, full: bool = False, bench_weights: int = 1_000_000,
            repeat: int = 7, bench: bool = True, codec_files: Optional[List[str]] = None,
            top: int = 15, progress: Progress = None, run: bool = False,
            run_options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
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

    vals, info = weight_values(model, sample, full, progress)
    stats = value_stats(vals)
    if stats:
        stats["source"] = info
    del vals
    report["weights"] = stats

    decodable = _decodable(model)
    if bench and decodable:
        groups: Dict[str, List[Tensor]] = defaultdict(list)
        for t in decodable:
            groups[t.dtype].append(t)
        rows = []
        for dtype, ts in sorted(groups.items(), key=lambda kv: -sum(t.params for t in kv[1])):
            if progress:
                progress(f"timing the {dtype} decoder")
            rows.append(C.bench_storage_type(dtype, ts, bench_weights, repeat,
                                             total_weights=sum(t.params for t in ts)))
        projected = sum(r.get("projected_decode_s_for_all", 0.0) for r in rows)
        decoded = sum(r.get("weights_of_this_type", 0) for r in rows)
        dec: Dict[str, Any] = {
            "source": "first weights of each storage type in file order, as stored, decoded to float32",
            "repeat": repeat,
            "by_storage_type": rows,
            "projected_total_decode_s": projected,
            "projected_million_weights_per_second": decoded / projected / 1e6 if projected else 0.0,
            "weights_covered": decoded,
        }
        if full:
            if progress:
                progress("decoding every weight")
            measured = [C.full_decode(d, ts) for d, ts in groups.items()]
            secs = sum(m["decode_s"] for m in measured)
            dec["measured_total"] = {"by_storage_type": measured, "decode_s": secs,
                                     "million_weights_per_second": decoded / secs / 1e6 if secs else 0.0}
        report["decode"] = dec

    if codec_files and decodable:
        # Plug-ins get the main storage type's first weights, as the model holds them.
        groups2: Dict[str, List[Tensor]] = defaultdict(list)
        for t in decodable:
            groups2[t.dtype].append(t)
        dtype, ts = max(groups2.items(), key=lambda kv: sum(t.params for t in kv[1]))
        n = min(bench_weights, sum(t.params for t in ts))
        x = _plugin_input(ts, n)
        per_weight = sum(t.nbytes for t in ts) / max(1, sum(t.params for t in ts))
        report["plugins"] = {
            "storage_type": dtype,
            "input": "int8 codes as stored" if x.dtype == np.int8 else "decoded float32 values",
            "codecs": [C.bench_plugin(C.load_codec_file(f), x, repeat, int(per_weight * x.size), params)
                       for f in codec_files],
        }
    from . import insights as I
    from . import runtime as R

    can_run, why = R.available(model)
    if run and can_run:
        report["run"] = R.run(model, progress=progress, **(run_options or {}))
    elif run:
        report["run_unavailable"] = why
    elif can_run:
        report["run_hint"] = ("Add --run to measure inference and training time on this machine "
                              "(torch and transformers are installed).")
    impact = I.decode_impact(report)
    if impact:
        report["decode_impact"] = impact
    report["insights"] = I.insights(report)
    report["seconds"] = time.perf_counter() - t0
    return report


def _plugin_input(tensors: List[Tensor], n: int) -> np.ndarray:
    """The first n weights for a plug-in codec: int8 codes if the model stores them, else float32 values."""
    parts, have = [], 0
    for t in tensors:
        if have >= n:
            break
        if t.dtype in ("I8", "INT8", "int8"):
            parts.append(np.asarray(t.read_raw(n - have)).astype(np.int8))
        elif t.dtype == "Q8_0":
            raw = np.asarray(t.raw_prefix(t.read_raw(n - have), n - have)).reshape(-1, 34)
            parts.append(raw[:, 2:].copy().view(np.int8).reshape(-1)[: n - have])
        else:
            parts.append(t.values(n - have).astype(np.float32))
        have += parts[-1].size
    return np.concatenate(parts)[:n]
