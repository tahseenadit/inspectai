"""Decode benchmark for the model's own encoding, and optional plug-in codecs.

The benchmark takes the first N weights of each storage type in the file, as they
are stored, loads them into memory (so disk speed is not part of the number) and
times the format's own decoder turning them into float32 values.

Your own codec can be added with ``--codec my_codec.py``; see ``load_codec_file``.
"""

from __future__ import annotations

import importlib.util
import math
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .formats import Tensor


def _times(fn: Callable[[], Any], repeat: int) -> List[float]:
    times = []
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def _median_time(fn: Callable[[], Any], repeat: int) -> float:
    return statistics.median(_times(fn, repeat))


def _verdict(points: List[Dict[str, Any]]) -> Dict[str, Any]:
    first, last = points[0], points[-1]
    ratio = (last["million_weights_per_second"] / first["million_weights_per_second"]
             if first["million_weights_per_second"] else 0.0)
    xs = [p["weights"] for p in points]
    ys = [p["decode_ms"] for p in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    a = my - b * mx
    if 0.85 <= ratio <= 1.15:
        verdict = "linear"
    elif ratio > 1.15:
        verdict = "not linear: faster per weight on bigger inputs"
    else:
        verdict = "not linear: slower per weight on bigger inputs (e.g. data no longer fits in cache)"
    return {
        "points": points,
        "throughput_ratio_largest_vs_smallest": ratio,
        "linear": verdict == "linear",
        "verdict": verdict,
        "fixed_overhead_ms": max(0.0, a),
        "ns_per_weight": b * 1e6,
    }


def _scaling(decode_k: Callable[[int], Callable[[], Any]], weights: int, repeat: int) -> Dict[str, Any]:
    points = []
    for frac in (8, 4, 2, 1):
        k = weights // frac
        fn = decode_k(k)
        fn()  # warm up
        m = min(_times(fn, max(7, repeat)))  # best run: least disturbed by other work on the machine
        points.append({"weights": k, "decode_ms": m * 1000,
                       "million_weights_per_second": k / m / 1e6 if m > 0 else math.inf})
    return _verdict(points)


def bench_storage_type(dtype: str, tensors: List[Tensor], n: int, repeat: int, scaling: bool = True,
                       total_weights: Optional[int] = None) -> Dict[str, Any]:
    """Time the model's decoder for one storage type on its first n stored weights."""
    parts, have = [], 0
    for t in tensors:
        if have >= n:
            break
        want = n - have
        parts.append(np.array(t.raw_prefix(t.read_raw(want), want)))  # copy into memory
        have += min(t.params, -(-want // t.block) * t.block)
    proto = tensors[0]
    raw = np.concatenate(parts) if len(parts) > 1 else parts[0]
    decode = proto.decode
    weights = int(np.asarray(decode(raw)).size)
    med = _median_time(lambda: decode(raw), repeat)
    res: Dict[str, Any] = {
        "storage_type": dtype,
        "decoder": proto.decoder,
        "weights": weights,
        "stored_bytes": int(raw.nbytes),
        "decode_median_ms": med * 1000,
        "million_weights_per_second": weights / med / 1e6 if med > 0 else math.inf,
        "repeat": repeat,
    }
    if total_weights and med > 0:
        res["weights_of_this_type"] = total_weights
        res["projected_decode_s_for_all"] = total_weights / (weights / med)
    if scaling and weights >= 8 * 4096:
        def decode_k(k):
            part = np.ascontiguousarray(proto.raw_prefix(raw, k))
            return lambda: decode(part)
        res["scaling"] = _scaling(decode_k, weights, repeat)
    return res


def full_decode(dtype: str, tensors: List[Tensor]) -> Dict[str, Any]:
    """Decode every weight of one storage type once; time only the decoding."""
    total_t, weights = 0.0, 0
    for t in tensors:
        raw = np.array(t.read_raw(None))
        t0 = time.perf_counter()
        out = t.decode(raw)
        total_t += time.perf_counter() - t0
        weights += int(np.asarray(out).size)
    return {"storage_type": dtype, "weights": weights, "decode_s": total_t,
            "million_weights_per_second": weights / total_t / 1e6 if total_t else math.inf}


# ---------------------------------------------------------------------- plug-ins


class PluginCodec:
    def __init__(self, module, path):
        self.m = module
        self.name = getattr(module, "name", None) or os.path.splitext(os.path.basename(path))[0]
        self.description = getattr(module, "description", "") or f"plug-in from {os.path.basename(path)}"

    def encode(self, x):
        data = self.m.encode(x)
        return data if isinstance(data, bytes) else bytes(data)

    def decode(self, data, n):
        return np.asarray(self.m.decode(data, n)).reshape(-1)

    def metadata_bytes(self, data):
        fn = getattr(self.m, "metadata_bytes", None)
        if fn is None:
            return None
        try:
            return int(fn(data))
        except TypeError:
            return int(fn())


def load_codec_file(path: str) -> PluginCodec:
    """Load a codec from a Python file.

    The file defines ``encode(x: np.ndarray) -> bytes`` and ``decode(data: bytes, n: int)
    -> np.ndarray``, and optionally ``name``, ``description`` and ``metadata_bytes(data)``.
    ``x`` is the model's first N weights: int8 codes when the model stores int8 codes
    (Q8_0, I8), otherwise the decoded float32 values.
    """
    spec = importlib.util.spec_from_file_location("inspectai_user_codec", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn in ("encode", "decode"):
        if not callable(getattr(module, fn, None)):
            raise ValueError(f"{path} must define {fn}()")
    return PluginCodec(module, path)


def bench_plugin(codec: PluginCodec, x: np.ndarray, repeat: int, stored_bytes: int,
                 total_weights: Optional[int] = None) -> Dict[str, Any]:
    n = int(x.size)
    res: Dict[str, Any] = {"codec": codec.name, "description": codec.description, "weights": n,
                           "input": str(x.dtype)}
    try:
        t0 = time.perf_counter()
        data = codec.encode(x)
        enc = time.perf_counter() - t0
        out = codec.decode(data, n)
        exact = bool(out.size == n and np.array_equal(out.astype(x.dtype, copy=False), x))
        med = _median_time(lambda: codec.decode(data, n), repeat)
        res.update({
            "encoded_bytes": len(data),
            "bits_per_weight": len(data) * 8 / n if n else 0.0,
            "saving_pct_vs_model_storage": 100.0 * (1 - len(data) / stored_bytes) if stored_bytes else 0.0,
            "decoder_metadata_bytes": codec.metadata_bytes(data),
            "encode_ms": enc * 1000,
            "decode_median_ms": med * 1000,
            "million_weights_per_second": n / med / 1e6 if med > 0 else math.inf,
            "exact": exact,
            "repeat": repeat,
        })
        if total_weights and med > 0:
            res["projected_decode_s_for_all"] = total_weights / (n / med)
        if n >= 8 * 4096:
            def decode_k(k):
                part = np.ascontiguousarray(x[:k])
                d = codec.encode(part)
                return lambda: codec.decode(d, k)
            res["scaling"] = _scaling(decode_k, n, repeat)
    except Exception as exc:  # a plug-in may fail; report it rather than stop
        res["error"] = f"{type(exc).__name__}: {exc}"
    return res
