"""Read tensor names, shapes, storage types and stored bytes from model files.

Every tensor keeps two things apart: the data **as the model stores it**
(``read_raw``) and the model format's own **decoder** (``decode``), which turns
that stored data into the float values the model computes with. The decode
benchmark times exactly that step, for exactly the encoding the file uses.

Only NumPy is needed for safetensors, GGUF and .npy/.npz files. ONNX needs the
``onnx`` package, PyTorch checkpoints need ``torch``, and GGUF quantization
types other than Q8_0 and Q4_0 are decoded with the ``gguf`` package; each is
imported only when needed.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


class ModelFormatError(Exception):
    """The file could not be read as a model."""


RawReader = Callable[[Optional[int]], np.ndarray]
Decoder = Callable[[np.ndarray], np.ndarray]


@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str  # storage type as the format names it: F16, BF16, Q4_K, F8_E4M3, I32 ...
    nbytes: int  # bytes on disk
    file: str
    # Stored data for the first k weights (whole blocks for block formats), or all with None.
    read_raw: Optional[RawReader] = None
    # The format's decoder: stored data -> float32 values. None when it can't be decoded here.
    decode: Optional[Decoder] = None
    decoder: str = ""  # which implementation decodes it
    role: str = "weights"  # "weights", "buffer" (masks, caches ...) or "quant metadata" (scales, zero points ...)
    kind: str = ""  # for buffers: what it is, e.g. "attention mask"
    logical_params: Optional[int] = None  # for packed tensors: weights held, not array elements
    not_decoded_reason: str = ""
    block: int = 1  # weights per block (block formats such as Q4_K)
    raw_per_block: int = 1  # stored units (bytes for block formats) per block

    def raw_prefix(self, raw: np.ndarray, k: int) -> np.ndarray:
        """The part of raw that holds the first k weights (whole blocks)."""
        return raw[: -(-k // self.block) * self.raw_per_block]

    @property
    def params(self) -> int:
        if self.logical_params is not None:
            return self.logical_params
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def values(self, k: Optional[int] = None) -> np.ndarray:
        """Decoded float32 values (the first k, or all)."""
        out = np.asarray(self.decode(self.read_raw(k))).reshape(-1)
        return out if k is None else out[:k]


@dataclass
class Model:
    path: str
    format: str
    files: List[str]
    tensors: List[Tensor]
    metadata: Dict[str, Any] = field(default_factory=dict)  # config.json / GGUF KV / ONNX info
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- decoders

def _widen(a: np.ndarray) -> np.ndarray:
    return np.asarray(a).astype(np.float32)


def _bf16(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw).astype(np.uint32) << 16).view(np.float32)


def _f8_e4m3_table() -> np.ndarray:
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            t[b] = np.nan
        elif e == 0:
            t[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            t[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t


_E4M3 = _f8_e4m3_table()


def _f8_e4m3(raw: np.ndarray) -> np.ndarray:
    return _E4M3[np.asarray(raw)]


def _f8_e5m2(raw: np.ndarray) -> np.ndarray:
    # E5M2 is the top byte of an IEEE half.
    return (np.asarray(raw).astype(np.uint16) << 8).view(np.float16).astype(np.float32)


def _q8_0(raw: np.ndarray) -> np.ndarray:
    blocks = np.asarray(raw).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def _q4_0(raw: np.ndarray) -> np.ndarray:
    blocks = np.asarray(raw).reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:]
    q = np.concatenate([(qs & 0x0F), (qs >> 4)], axis=1).astype(np.int8) - 8
    return (q.astype(np.float32) * d).reshape(-1)


# --------------------------------------------------------------- raw readers

def _memmap(path: str, offset: int, dtype, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))


def _elem_reader(path: str, offset: int, dtype, n: int) -> RawReader:
    def read(k: Optional[int] = None) -> np.ndarray:
        return _memmap(path, offset, dtype, n if k is None else min(k, n))
    return read


def _block_reader(path: str, offset: int, n: int, block: int, bsize: int) -> RawReader:
    blocks = n // block

    def read(k: Optional[int] = None) -> np.ndarray:
        b = blocks if k is None else min(blocks, -(-k // block))
        return np.asarray(_memmap(path, offset, np.uint8, b * bsize))
    return read


# Quantization metadata tensors used by GPTQ, AWQ, bitsandbytes, FP8 checkpoints and others.
_META_RE = re.compile(
    r"(^|[._])(scales?|qzeros|zeros|g_idx|absmax|SCB|weight_scale|weight_scale_inv|input_scale|"
    r"quant_map|quant_state.*|zero_point|weight_zero_point|nested_absmax|nested_quant_map)$"
)
_PACKED_RE = re.compile(r"(^|[._])(qweight|weight_packed)$")


def _quant_bits(meta: Dict[str, Any]) -> Optional[int]:
    q = (meta.get("config") or {}).get("quantization_config") or {}
    for k in ("bits", "w_bit", "weight_bits"):
        if isinstance(q.get(k), int):
            return q[k]
    return None


# Stored tensors that are not learned parameters: fixed masks, caches, running statistics.
_BUFFER_NAMES = [
    (re.compile(r"(^|[._])masked_bias$"), "attention mask fill value"),
    (re.compile(r"(^|[._])(causal_mask|attn_mask|attention_mask|bias_mask|mask)$"), "attention mask"),
    (re.compile(r"(^|[._])position_ids$"), "position ids"),
    (re.compile(r"(^|[._])token_type_ids$"), "token type ids"),
    (re.compile(r"(^|[._])inv_freq$"), "rotary frequencies"),
    (re.compile(r"(^|[._])(cos_cached|sin_cached|_cos_cached|_sin_cached|cos|sin)$"), "rotary cache"),
    (re.compile(r"(^|[._])(running_mean|running_var)$"), "batch-norm running statistics"),
    (re.compile(r"(^|[._])num_batches_tracked$"), "batch-norm counter"),
]


def _looks_like_mask(t: Tensor) -> bool:
    """A square 2-D+ tensor holding only 0 and 1, e.g. GPT-2's stored causal mask in h.N.attn.bias."""
    if len(t.shape) < 2 or t.shape[-1] != t.shape[-2] or t.shape[-1] < 16 or t.decode is None or t.read_raw is None:
        return False
    try:
        head = np.asarray(t.values(4096))
        raw = t.read_raw(None)
        n = raw.size // t.raw_per_block
        tail = np.asarray(t.decode(np.asarray(raw[(n - 1) * t.raw_per_block:]))).reshape(-1)
    except Exception:
        return False
    vals = np.concatenate([head, tail])
    return bool(vals.size and np.all((vals == 0) | (vals == 1)))


def mark_buffers(tensors: List[Tensor]) -> None:
    for t in tensors:
        if t.role != "weights":
            continue
        for rx, kind in _BUFFER_NAMES:
            if rx.search(t.name):
                if kind == "rotary cache" and "rotary" not in t.name and "rope" not in t.name:
                    continue
                t.role, t.kind = "buffer", kind
                break
        else:
            if _looks_like_mask(t):
                t.role, t.kind = "buffer", "attention mask"


def mark_quant_tensors(tensors: List[Tensor], meta: Dict[str, Any]) -> None:
    """Tag scale/zero-point tensors as metadata and count the weights held by packed tensors."""
    bits = _quant_bits(meta)
    for t in tensors:
        if _META_RE.search(t.name):
            t.role = "quant metadata"
        elif _PACKED_RE.search(t.name):
            if bits and t.dtype in ("I32", "int32", "INT32"):
                n = 1
                for d in t.shape:
                    n *= d
                t.logical_params = n * (32 // bits)
            t.decode = None
            t.not_decoded_reason = f"packed {bits or '?'}-bit weights; their decoder needs the scales and zero points"


# ----------------------------------------------------------------- safetensors

_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
    "BOOL": np.bool_, "F8_E4M3": np.uint8, "F8_E5M2": np.uint8,
}
_ST_DECODERS: Dict[str, Tuple[Decoder, str]] = {
    "F64": (_widen, "FP64 to FP32 cast"), "F32": (_widen, "none, already FP32"),
    "F16": (_widen, "FP16 to FP32 cast"), "BF16": (_bf16, "BF16 to FP32 shift"),
    "F8_E4M3": (_f8_e4m3, "FP8 E4M3 lookup"), "F8_E5M2": (_f8_e5m2, "FP8 E5M2 -> float16 -> float32"),
    "I8": (_widen, "int8 -> float32"), "U8": (_widen, "uint8 -> float32"),
    "I16": (_widen, "int16 -> float32"), "I32": (_widen, "int32 -> float32"),
}


def read_safetensors(path: str) -> Tuple[List[Tensor], Dict[str, Any]]:
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ModelFormatError(f"{path}: too short to be a safetensors file")
        (n,) = struct.unpack("<Q", head)
        if n > 100_000_000:
            raise ModelFormatError(f"{path}: not a safetensors file")
        try:
            header = json.loads(f.read(n))
        except ValueError as exc:
            raise ModelFormatError(f"{path}: bad safetensors header ({exc})") from None
    base = 8 + n
    meta = header.pop("__metadata__", None) or {}
    tensors = []
    for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        dtype = info["dtype"]
        start, end = info["data_offsets"]
        shape = tuple(int(x) for x in info["shape"])
        np_type = _ST_DTYPES.get(dtype)
        t = Tensor(name, shape, dtype, end - start, path)
        if np_type is not None:
            t.read_raw = _elem_reader(path, base + start, np_type, (end - start) // np.dtype(np_type).itemsize)
            if dtype in _ST_DECODERS:
                t.decode, t.decoder = _ST_DECODERS[dtype]
        if t.decode is None:
            t.not_decoded_reason = f"{dtype} is not a weight encoding"
        tensors.append(t)
    return tensors, meta


# ------------------------------------------------------------------------ GGUF

# id: (name, weights per block, bytes per block), from ggml.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
}

# Bits per weight that hold the weight codes themselves; the rest of each block is decoder
# metadata (scales, mins, sub-block scales). Only listed where the layout makes the split exact.
GGML_CODE_BITS: Dict[str, int] = {
    "Q4_0": 4, "Q4_1": 4, "Q5_0": 5, "Q5_1": 5, "Q8_0": 8, "Q8_1": 8,
    "Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_K": 8, "IQ4_NL": 4, "IQ4_XS": 4,
}

GGML_DESCRIPTIONS: Dict[str, str] = {
    "Q4_0": "blocks of 32: 4-bit codes + 1 FP16 scale",
    "Q4_1": "blocks of 32: 4-bit codes + FP16 scale and min",
    "Q5_0": "blocks of 32: 5-bit codes + 1 FP16 scale",
    "Q5_1": "blocks of 32: 5-bit codes + FP16 scale and min",
    "Q8_0": "blocks of 32: 8-bit codes + 1 FP16 scale",
    "Q8_1": "blocks of 32: 8-bit codes + FP16 scale and sum",
    "Q2_K": "super-blocks of 256: 2-bit codes, 4-bit sub-block scales and mins, FP16 super scales",
    "Q3_K": "super-blocks of 256: 3-bit codes, 6-bit sub-block scales, FP16 super scale",
    "Q4_K": "super-blocks of 256: 4-bit codes, 6-bit sub-block scales and mins, FP16 super scales",
    "Q5_K": "super-blocks of 256: 5-bit codes, 6-bit sub-block scales and mins, FP16 super scales",
    "Q6_K": "super-blocks of 256: 6-bit codes, 8-bit sub-block scales, FP16 super scale",
    "Q8_K": "super-blocks of 256: 8-bit codes, FP32 scale, block sums",
    "IQ4_NL": "blocks of 32: 4-bit indexes into a fixed non-linear 16-value codebook + FP16 scale",
    "IQ4_XS": "super-blocks of 256: 4-bit indexes into a non-linear codebook, 6-bit sub-block scales",
    "IQ2_XXS": "super-blocks of 256: indexes into a built-in lattice codebook (about 2.06 bits/weight)",
    "IQ2_XS": "super-blocks of 256: indexes into a built-in lattice codebook (about 2.31 bits/weight)",
    "IQ2_S": "super-blocks of 256: indexes into a built-in lattice codebook (about 2.5 bits/weight)",
    "IQ3_XXS": "super-blocks of 256: indexes into a built-in lattice codebook (about 3.06 bits/weight)",
    "IQ3_S": "super-blocks of 256: indexes into a built-in lattice codebook (about 3.44 bits/weight)",
    "IQ1_S": "super-blocks of 256: indexes into a built-in lattice codebook (about 1.56 bits/weight)",
    "IQ1_M": "super-blocks of 256: indexes into a built-in lattice codebook (about 1.75 bits/weight)",
    "TQ1_0": "ternary weights, 1.69 bits/weight", "TQ2_0": "ternary weights, 2.06 bits/weight",
    "MXFP4": "blocks of 32: FP4 (E2M1) values + shared 8-bit exponent",
    "NVFP4": "blocks of 64: FP4 (E2M1) values + FP8 scales",
}
# Codebooks the decoder carries built in (not stored in the file): name -> entries x bytes.
GGML_BUILTIN_CODEBOOKS: Dict[str, Tuple[int, int]] = {
    "IQ4_NL": (16, 1), "IQ4_XS": (16, 1), "IQ2_XXS": (256, 8), "IQ2_XS": (512, 8), "IQ2_S": (1024, 8),
    "IQ3_XXS": (256, 4), "IQ3_S": (512, 4), "IQ1_S": (2048, 8), "IQ1_M": (2048, 8),
}

_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _ArrayInfo:
    def __init__(self, count: int):
        self.count = count

    def __repr__(self):
        return f"[{self.count} items]"


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt: str):
        size = struct.calcsize(fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise ModelFormatError("unexpected end of GGUF header")
        return struct.unpack(fmt, data)[0]

    def string(self) -> str:
        return self.f.read(self.read("<Q")).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _GGUF_SCALARS:
            return self.read(_GGUF_SCALARS[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype = self.read("<I")
            count = self.read("<Q")
            if etype in _GGUF_SCALARS and count > 64:
                self.f.seek(struct.calcsize(_GGUF_SCALARS[etype]) * count, os.SEEK_CUR)
                return _ArrayInfo(count)
            items = [self.value(etype) for _ in range(count)]
            return _ArrayInfo(count) if count > 64 else items
        raise ModelFormatError(f"unknown GGUF value type {vtype}")


def _gguf_package_decoder(tname: str) -> Optional[Decoder]:
    try:
        import gguf
        from gguf import quants
    except ImportError:
        return None
    try:
        qtype = gguf.GGMLQuantizationType[tname]
    except KeyError:
        return None

    def decode(raw: np.ndarray) -> np.ndarray:
        return quants.dequantize(np.asarray(raw).reshape(1, -1), qtype).reshape(-1)
    return decode


def read_gguf(path: str) -> Tuple[List[Tensor], Dict[str, Any]]:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ModelFormatError(f"{path}: not a GGUF file")
        r = _Reader(f)
        version = r.read("<I")
        if version < 2:
            raise ModelFormatError(f"{path}: GGUF version {version} is too old")
        n_tensors = r.read("<Q")
        n_kv = r.read("<Q")
        meta: Dict[str, Any] = {"gguf.version": version}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.read("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.read("<I")
            dims = [r.read("<Q") for _ in range(nd)]
            infos.append((name, tuple(reversed(dims)), r.read("<I"), r.read("<Q")))
        align = int(meta.get("general.alignment", 32) or 32)
        base = (f.tell() + align - 1) // align * align
    tensors = []
    elem = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "BF16": np.uint16,
            "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64}
    for name, shape, ttype, offset in infos:
        tname, block, bsize = GGML_TYPES.get(ttype, (f"type{ttype}", 0, 0))
        n = 1
        for d in shape:
            n *= d
        t = Tensor(name, shape, tname, n // block * bsize if block else 0, path)
        start = base + offset
        if tname in elem:
            t.read_raw = _elem_reader(path, start, elem[tname], n)
            t.decode, t.decoder = (_bf16, "BF16 to FP32 shift") if tname == "BF16" else \
                (_widen, "none, already FP32" if tname == "F32" else f"{tname} to FP32 cast")
        elif block:
            t.read_raw = _block_reader(path, start, n, block, bsize)
            t.block, t.raw_per_block = block, bsize
            if tname == "Q8_0":
                t.decode, t.decoder = _q8_0, "inspectai (NumPy)"
            elif tname == "Q4_0":
                t.decode, t.decoder = _q4_0, "inspectai (NumPy)"
            else:
                dec = _gguf_package_decoder(tname)
                if dec is not None:
                    t.decode, t.decoder = dec, "gguf package (NumPy)"
                else:
                    t.not_decoded_reason = f"decoding {tname} needs the gguf package: pip install gguf"
        tensors.append(t)
    return tensors, meta


# ------------------------------------------------------------------------ ONNX

def read_onnx(path: str) -> Tuple[List[Tensor], Dict[str, Any]]:
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        raise ModelFormatError("reading ONNX files needs the onnx package: pip install onnx") from None
    model = onnx.load(path)
    graph = model.graph
    ops: Dict[str, int] = {}
    for node in graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    # Inputs 1 and 2 of DequantizeLinear are the scale and zero point.
    meta_names = set()
    for node in graph.node:
        if node.op_type in ("DequantizeLinear", "QuantizeLinear", "MatMulInteger", "QLinearMatMul",
                            "MatMulNBits", "DynamicQuantizeLinear"):
            meta_names.update(node.input[1:])
    type_names = {v: k for k, v in onnx.TensorProto.DataType.items()}
    sizes = {"FLOAT": 4, "FLOAT16": 2, "BFLOAT16": 2, "DOUBLE": 8, "INT8": 1, "UINT8": 1,
             "INT16": 2, "INT32": 4, "INT64": 8, "FLOAT8E4M3FN": 1, "FLOAT8E5M2": 1, "INT4": 0.5, "UINT4": 0.5}
    tensors = []
    for init in graph.initializer:
        shape = tuple(int(d) for d in init.dims)
        dtype = type_names.get(init.data_type, str(init.data_type))
        n = 1
        for d in shape:
            n *= d

        def read_raw(k=None, init=init):
            a = numpy_helper.to_array(init).reshape(-1)
            return a if k is None else a[:k]

        t = Tensor(init.name, shape, dtype, int(n * sizes.get(dtype, 4)), path, read_raw)
        if dtype in ("FLOAT", "FLOAT16", "DOUBLE", "BFLOAT16", "INT8", "UINT8", "INT4", "UINT4"):
            t.decode = _widen
            t.decoder = "none, already FP32" if dtype == "FLOAT" else f"{dtype.lower()} -> float32"
        else:
            t.not_decoded_reason = f"{dtype} is not a weight encoding"
        if init.name in meta_names:
            t.role = "quant metadata"
        tensors.append(t)
    meta = {
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "opset": ", ".join(f"{o.domain or 'ai.onnx'} {o.version}" for o in model.opset_import),
        "graph": graph.name,
        "nodes": len(graph.node),
        "ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
        "inputs": [i.name for i in graph.input if i.name not in {t.name for t in graph.initializer}],
        "outputs": [o.name for o in graph.output],
    }
    return tensors, meta


# ----------------------------------------------------------------- NumPy files

def read_numpy(path: str) -> Tuple[List[Tensor], Dict[str, Any]]:
    if path.endswith(".npy"):
        arrays = [(os.path.splitext(os.path.basename(path))[0], np.load(path, mmap_mode="r"))]
    else:
        z = np.load(path)
        arrays = [(k, z[k]) for k in z.files]
    tensors = []
    for name, arr in arrays:
        flat = arr.reshape(-1)
        t = Tensor(name, tuple(arr.shape), str(arr.dtype), arr.nbytes, path,
                   lambda k=None, a=flat: a if k is None else a[:k])
        if arr.dtype.kind in "fiu":
            t.decode = _widen
            t.decoder = "none, already FP32" if arr.dtype == np.float32 else f"{arr.dtype} -> float32"
        tensors.append(t)
    return tensors, {}


# --------------------------------------------------------------------- PyTorch

def read_torch(path: str) -> Tuple[List[Tensor], Dict[str, Any]]:
    try:
        import torch
    except ImportError:
        raise ModelFormatError(
            "reading PyTorch checkpoints needs torch (pip install torch), "
            "or convert the model to safetensors first"
        ) from None
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:  # older torch without mmap
        obj = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "module"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
    if not isinstance(obj, dict):
        raise ModelFormatError(f"{path}: expected a state dict of tensors")
    tensors = []
    for name, x in obj.items():
        if not hasattr(x, "shape") or not hasattr(x, "dtype"):
            continue
        dtype = str(x.dtype).replace("torch.", "")
        flat = x.detach().reshape(-1)

        def read_raw(k=None, flat=flat):
            return flat if k is None else flat[:k]

        def decode(raw):
            return raw.float().numpy()

        t = Tensor(name, tuple(x.shape), dtype, x.numel() * x.element_size(), path, read_raw)
        if x.is_floating_point() or dtype in ("int8", "uint8"):
            t.decode, t.decoder = decode, f"torch {dtype} -> float32"
        tensors.append(t)
    return tensors, {}


# --------------------------------------------------------------------- opening

_READERS = {
    ".safetensors": ("safetensors", read_safetensors),
    ".gguf": ("gguf", read_gguf),
    ".onnx": ("onnx", read_onnx),
    ".npy": ("numpy", read_numpy),
    ".npz": ("numpy", read_numpy),
    ".pt": ("pytorch", read_torch),
    ".pth": ("pytorch", read_torch),
    ".bin": ("pytorch", read_torch),
    ".ckpt": ("pytorch", read_torch),
}


def _sniff(path: str) -> Optional[str]:
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"GGUF":
        return ".gguf"
    if head[:6] == b"\x93NUMPY":
        return ".npy"
    if head[:2] == b"PK":
        return ".pt"
    if len(head) >= 9 and head[8:9] == b"{":
        return ".safetensors"
    return None


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


_HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]*(/[\w.-]+)?$")
_SUPPORTED = ("a .safetensors, .gguf, .onnx, .pt/.pth/.bin or .npy/.npz file, a folder that holds one "
              "(for example a Hugging Face model folder), or a Hugging Face model id such as gpt2")


def _missing_message(given: str, path: str) -> str:
    return (f"{given}: no such file or folder (looked for {path}).\n"
            f"PATH must point to a model you have: {_SUPPORTED}.\n"
            "Example: inspectai model ~/models/gpt2/model.safetensors")


HUB_PATTERNS = ["*.safetensors", "*.safetensors.index.json", "config.json"]


def download_from_hub(repo_id: str) -> str:
    """Download a model's safetensors weights and config.json from the Hugging Face Hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ModelFormatError(
            f"{repo_id}: no such file or folder here. If it is a Hugging Face model id, install "
            "huggingface_hub to download it (pip install huggingface_hub), or download it yourself and pass the folder.\n"
            f"PATH must point to a model you have: {_SUPPORTED}."
        ) from None
    try:
        folder = snapshot_download(repo_id, allow_patterns=HUB_PATTERNS)
    except Exception as exc:  # network, unknown repo, gated model ...
        raise ModelFormatError(
            f"{repo_id}: not a local file or folder, and downloading it from Hugging Face failed "
            f"({type(exc).__name__}: {exc}).\nPATH must point to a model you have: {_SUPPORTED}."
        ) from None
    if not any(n.endswith(".safetensors") for n in os.listdir(folder)):
        raise ModelFormatError(
            f"{repo_id}: this Hugging Face repo has no .safetensors weights. Download the file you want "
            "(for example a .gguf) and pass its path instead."
        )
    return folder


def open_model(path: str) -> Model:
    given = path
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        if _HF_ID.match(given):
            path = download_from_hub(given)
        else:
            raise ModelFormatError(_missing_message(given, path))
    if os.path.isdir(path):
        model = _open_dir(path)
    else:
        ext = os.path.splitext(path)[1].lower()
        if ext not in _READERS:
            ext = _sniff(path) or ext
        if ext not in _READERS:
            raise ModelFormatError(
                f"{path}: unknown model format. Supported: safetensors, GGUF, ONNX, PyTorch (.pt/.pth/.bin), "
                ".npy/.npz, or a Hugging Face model folder"
            )
        fmt, reader = _READERS[ext]
        tensors, meta = reader(path)
        model = Model(path, fmt, [path], tensors, meta)
        cfg = os.path.join(os.path.dirname(path), "config.json")
        if fmt in ("safetensors", "pytorch") and os.path.exists(cfg):
            model.metadata.setdefault("config", _read_json(cfg))
    mark_quant_tensors(model.tensors, model.metadata)
    mark_buffers(model.tensors)
    return model


def _open_dir(path: str) -> Model:
    names = sorted(os.listdir(path))
    for exts, fmt, reader in (
        ((".safetensors",), "safetensors", read_safetensors),
        ((".gguf",), "gguf", read_gguf),
        ((".bin", ".pt", ".pth"), "pytorch", read_torch),
        ((".onnx",), "onnx", read_onnx),
    ):
        files = [os.path.join(path, n) for n in names if n.lower().endswith(exts)
                 and not n.startswith("training_args")]
        if files:
            break
    else:
        raise ModelFormatError(f"{path}: no model weights found (safetensors, GGUF, PyTorch or ONNX)")
    if fmt in ("gguf", "onnx"):
        files = files[:1]
    tensors: List[Tensor] = []
    meta: Dict[str, Any] = {}
    for f in files:
        t, m = reader(f)
        tensors.extend(t)
        for k, v in m.items():
            meta.setdefault(k, v)
    cfg = os.path.join(path, "config.json")
    if os.path.exists(cfg):
        meta["config"] = _read_json(cfg)
    model = Model(path, fmt, files, tensors, meta)
    if len(files) > 1:
        model.notes.append(f"{len(files)} weight shards")
    return model
