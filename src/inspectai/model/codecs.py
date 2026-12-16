"""Codecs for INT8 weight streams, size projections and the decode benchmark.

A codec here is anything with ``encode(q) -> bytes`` and ``decode(data, n) ->
np.ndarray[int8]``. Built in: the INT4/INT8 bitmap codec, zlib, lzma, bz2 and
zstd (when the ``zstandard`` package is installed). Your own codec can be
plugged in with ``--codec my_codec.py``; see ``load_codec_file``.
"""

from __future__ import annotations

import bz2
import heapq
import importlib.util
import lzma
import math
import os
import statistics
import struct
import time
import zlib
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------- projections


def histogram_int8(q: np.ndarray) -> np.ndarray:
    """Counts for the 256 int8 values, index 0 is -128."""
    return np.bincount(q.view(np.uint8).astype(np.int64) ^ 0x80, minlength=256)


def entropy_bits(hist: np.ndarray) -> float:
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def huffman_lengths(hist: np.ndarray) -> Dict[int, int]:
    """Code length per symbol (index into hist) of an optimal Huffman code."""
    items = [(int(c), i, (i,)) for i, c in enumerate(hist) if c > 0]
    if not items:
        return {}
    if len(items) == 1:
        return {items[0][1]: 1}
    lengths = {s: 0 for _, s, _ in items}
    heapq.heapify(items)
    tie = 1000
    while len(items) > 1:
        c1, _, s1 = heapq.heappop(items)
        c2, _, s2 = heapq.heappop(items)
        for s in s1 + s2:
            lengths[s] += 1
        tie += 1
        heapq.heappush(items, (c1 + c2, tie, s1 + s2))
    return lengths


def limited_huffman_lengths(hist: np.ndarray, limit: int) -> Dict[int, int]:
    """Huffman code lengths no longer than limit bits (rare symbols get their counts raised)."""
    total = int(hist.sum())
    floor = max(1, total >> limit)
    while True:
        adj = np.where(hist > 0, np.maximum(hist, floor), 0)
        lengths = huffman_lengths(adj)
        if not lengths or max(lengths.values()) <= limit:
            return lengths
        floor *= 2


def huffman_projection(hist: np.ndarray, table_bits: int = 12, limit: int = 15) -> Dict[str, Any]:
    """Exact size of a canonical Huffman coding of the histogram, codes limited to limit bits (not timed)."""
    total = int(hist.sum())
    if not total:
        return {}
    optimal = huffman_lengths(hist)
    lengths = limited_huffman_lengths(hist, limit)
    if not lengths:
        return {}
    bits = sum(int(hist[s]) * l for s, l in lengths.items())
    opt_bits = sum(int(hist[s]) * l for s, l in optimal.items())
    max_len = max(lengths.values())
    symbols = len(lengths)
    # Canonical code: one length byte per possible symbol is enough to rebuild it.
    codebook_bytes = 256
    lookup_bits = min(max_len, table_bits)
    payload = (bits + 7) // 8
    return {
        "weights": total,
        "payload_bytes": payload,
        "bits_per_weight": bits / total,
        "saving_pct_vs_int8": 100.0 * (1 - payload / total),
        "max_code_length": max_len,
        "code_length_limit": limit,
        "unlimited_bits_per_weight": opt_bits / total,
        "unlimited_max_code_length": max(optimal.values()),
        "codebook_symbols": symbols,
        "codebook_bytes": codebook_bytes,
        "lookup_table_bits": lookup_bits,
        "lookup_table_bytes": (1 << lookup_bits) * 2,
        "note": "exact size from the histogram; decode speed is not measured for Huffman",
    }


def bitmap_projection(hist: np.ndarray) -> Dict[str, Any]:
    """Exact size of the INT4/INT8 bitmap codec for this histogram."""
    total = int(hist.sum())
    if not total:
        return {}
    small = int(hist[128 - 8:128 + 8].sum())  # values -8..7
    size = BitmapCodec.HEADER + (total + 7) // 8 + (small + 1) // 2 + (total - small)
    return {
        "weights": total,
        "signed_int4_count": small,
        "signed_int4_fraction": small / total,
        "int8_bytes": total,
        "predicted_packed_bytes": size,
        "predicted_bits_per_weight": size * 8 / total,
        "predicted_saving_pct": 100.0 * (1 - size / total),
    }


# ----------------------------------------------------------------------- codecs


class Codec:
    name = "codec"
    description = ""

    def encode(self, q: np.ndarray) -> bytes:
        raise NotImplementedError

    def decode(self, data: bytes, n: int) -> np.ndarray:
        raise NotImplementedError

    def metadata_bytes(self, data: bytes) -> int:
        """Bytes of the encoded data that describe it rather than hold weights."""
        return 0


class RawCodec(Codec):
    name = "raw int8 (copy)"
    description = "baseline: a plain copy of the int8 bytes"

    def encode(self, q):
        return q.tobytes()

    def decode(self, data, n):
        return np.frombuffer(data, dtype=np.int8, count=n).copy()


class BitmapCodec(Codec):
    """One bitmap bit per weight, a packed INT4 stream and a raw INT8 stream; no groups."""

    name = "int4/int8 bitmap"
    description = "one bitmap bit per weight, packed INT4 stream + raw INT8 stream; no groups"
    HEADER = 12

    def encode(self, q):
        q = np.ascontiguousarray(q, dtype=np.int8)
        mask = (q >= -8) & (q <= 7)
        small = q[mask]
        big = q[~mask]
        nib = (small.view(np.uint8) & 0x0F)
        if nib.size % 2:
            nib = np.append(nib, np.uint8(0))
        packed = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)
        head = struct.pack("<III", q.size, small.size, big.size)
        return head + np.packbits(mask).tobytes() + packed.tobytes() + big.tobytes()

    def decode(self, data, n):
        total, n4, n8 = struct.unpack_from("<III", data)
        buf = np.frombuffer(data, dtype=np.uint8, offset=self.HEADER)
        mbytes = (total + 7) // 8
        pbytes = (n4 + 1) // 2
        mask = np.unpackbits(buf[:mbytes], count=total).view(np.bool_)
        packed = buf[mbytes:mbytes + pbytes]
        nib = np.empty(pbytes * 2, dtype=np.uint8)
        nib[0::2] = packed & 0x0F
        nib[1::2] = packed >> 4
        small = ((nib[:n4].astype(np.int8) ^ 8) - 8).astype(np.int8)
        out = np.empty(total, dtype=np.int8)
        out[mask] = small
        out[~mask] = buf[mbytes + pbytes:mbytes + pbytes + n8].view(np.int8)
        return out

    def metadata_bytes(self, data):
        return self.HEADER


class _ByteCodec(Codec):
    def __init__(self, name, description, compress, decompress):
        self.name = name
        self.description = description
        self._c = compress
        self._d = decompress

    def encode(self, q):
        return self._c(q.tobytes())

    def decode(self, data, n):
        return np.frombuffer(self._d(data), dtype=np.int8, count=n)


def builtin_codecs() -> List[Codec]:
    codecs: List[Codec] = [
        RawCodec(),
        BitmapCodec(),
        _ByteCodec("zlib -6", "DEFLATE (Huffman + LZ77)", lambda b: zlib.compress(b, 6), zlib.decompress),
        _ByteCodec("lzma -1", "LZMA (range coder)", lambda b: lzma.compress(b, preset=1), lzma.decompress),
        _ByteCodec("bz2 -9", "BWT + Huffman", lambda b: bz2.compress(b, 9), bz2.decompress),
    ]
    try:
        import zstandard

        cctx = zstandard.ZstdCompressor(level=3)
        dctx = zstandard.ZstdDecompressor()
        codecs.append(_ByteCodec("zstd -3", "Zstandard (FSE/ANS + LZ)", cctx.compress, dctx.decompress))
    except ImportError:
        pass
    return codecs


class _PluginCodec(Codec):
    def __init__(self, module, path):
        self.m = module
        self.name = getattr(module, "name", None) or os.path.splitext(os.path.basename(path))[0]
        self.description = getattr(module, "description", "") or f"plug-in from {os.path.basename(path)}"

    def encode(self, q):
        data = self.m.encode(q)
        return bytes(data) if not isinstance(data, bytes) else data

    def decode(self, data, n):
        return np.asarray(self.m.decode(data, n)).astype(np.int8, copy=False).reshape(-1)

    def metadata_bytes(self, data):
        fn = getattr(self.m, "metadata_bytes", None)
        if fn is None:
            return 0
        try:
            return int(fn(data))
        except TypeError:
            return int(fn())


def load_codec_file(path: str) -> Codec:
    """Load a codec from a Python file.

    The file defines ``encode(q: np.ndarray[int8]) -> bytes`` and
    ``decode(data: bytes, n: int) -> np.ndarray[int8]``, and optionally
    ``name``, ``description`` and ``metadata_bytes(data) -> int``.
    """
    spec = importlib.util.spec_from_file_location("inspectai_user_codec", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn in ("encode", "decode"):
        if not callable(getattr(module, fn, None)):
            raise ValueError(f"{path} must define {fn}()")
    return _PluginCodec(module, path)


# -------------------------------------------------------------------- benchmark


def _time_decode(codec: Codec, data: bytes, n: int, repeat: int) -> List[float]:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        codec.decode(data, n)
        times.append(time.perf_counter() - t0)
    return times


def benchmark(codec: Codec, q: np.ndarray, repeat: int = 7, scaling: bool = True,
              total_weights: Optional[int] = None) -> Dict[str, Any]:
    n = int(q.size)
    res: Dict[str, Any] = {"codec": codec.name, "description": codec.description, "weights": n}
    try:
        t0 = time.perf_counter()
        data = codec.encode(q)
        enc = time.perf_counter() - t0
        out = codec.decode(data, n)
        exact = bool(out.size == n and np.array_equal(out, q))
        times = _time_decode(codec, data, n, repeat)
    except Exception as exc:  # a plug-in may fail; report it rather than stop
        res["error"] = f"{type(exc).__name__}: {exc}"
        return res
    med = statistics.median(times)
    meta = codec.metadata_bytes(data)
    res.update({
        "encoded_bytes": len(data),
        "bits_per_weight": len(data) * 8 / n if n else 0.0,
        "saving_pct_vs_int8": 100.0 * (1 - len(data) / n) if n else 0.0,
        "decoder_metadata_bytes": meta,
        "encode_ms": enc * 1000,
        "decode_median_ms": med * 1000,
        "decode_min_ms": min(times) * 1000,
        "million_weights_per_second": (n / med / 1e6) if med > 0 else math.inf,
        "exact": exact,
        "repeat": repeat,
    })
    if total_weights and med > 0:
        res["projected_full_model_decode_s"] = total_weights / (n / med)
    if scaling and n >= 8 * 4096:
        res["scaling"] = scaling_test(codec, q, repeat)
    return res


def scaling_test(codec: Codec, q: np.ndarray, repeat: int) -> Dict[str, Any]:
    """Decode N/8, N/4, N/2 and N weights; linear if time grows in step with N."""
    n = q.size
    points = []
    for frac in (8, 4, 2, 1):
        m = n // frac
        part = np.ascontiguousarray(q[:m])
        data = codec.encode(part)
        med = statistics.median(_time_decode(codec, data, m, max(3, repeat)))
        points.append({"weights": m, "decode_ms": med * 1000,
                       "million_weights_per_second": m / med / 1e6 if med > 0 else math.inf})
    first, last = points[0], points[-1]
    ratio = (last["million_weights_per_second"] / first["million_weights_per_second"]
             if first["million_weights_per_second"] else 0.0)
    # Fit time = a + b*n; a large fixed cost a means small inputs look slow.
    xs = [p["weights"] for p in points]
    ys = [p["decode_ms"] for p in points]
    mx, my = sum(xs) / 4, sum(ys) / 4
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    a = my - b * mx
    if 0.85 <= ratio <= 1.15:
        verdict = "linear"
    elif ratio > 1.15:
        verdict = "better than linear (fixed overhead dominates small inputs)"
    else:
        verdict = "worse than linear (slows down as size grows, e.g. cache effects)"
    return {
        "points": points,
        "throughput_ratio_largest_vs_smallest": ratio,
        "linear": verdict == "linear",
        "verdict": verdict,
        "fixed_overhead_ms": a,
        "ns_per_weight": b * 1e6,
    }
