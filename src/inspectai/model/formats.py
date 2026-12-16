"""Read tensor names, shapes, types and values from model files.

Only NumPy is needed for safetensors, GGUF and .npy/.npz files. ONNX needs the
``onnx`` package and PyTorch checkpoints need ``torch``; both are imported only
when such a file is opened. Values are read lazily (memory-mapped where the
format allows), so a large model is never loaded into memory as a whole.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


class ModelFormatError(Exception):
    """The file could not be read as a model."""


@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str  # the storage type as the format names it, e.g. F16, BF16, Q4_K
    nbytes: int  # bytes on disk
    file: str
    # Returns the values as a flat array: float32, or int8 for int8 storage.
    # None when the storage type cannot be decoded here (e.g. GGUF K-quants).
    loader: Optional[Callable[[], np.ndarray]] = None
    # For int8 storage: the int8 codes as stored (Q8_0, I8 ...), without scales.
    int8_loader: Optional[Callable[[], np.ndarray]] = None

    @property
    def params(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n


@dataclass
class Model:
    path: str
    format: str
    files: List[str]
    tensors: List[Tensor]
    metadata: Dict[str, Any] = field(default_factory=dict)  # config.json / GGUF KV / ONNX info
    notes: List[str] = field(default_factory=list)

    @property
    def file_bytes(self) -> int:
        return sum(os.path.getsize(f) for f in self.files)


# --------------------------------------------------------------------- helpers

def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def _memmap(path: str, offset: int, dtype, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))


# ----------------------------------------------------------------- safetensors

_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
    "BOOL": np.bool_, "F8_E4M3": np.uint8, "F8_E5M2": np.uint8,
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
    for name, info in header.items():
        dtype = info["dtype"]
        start, end = info["data_offsets"]
        shape = tuple(int(x) for x in info["shape"])
        np_type = _ST_DTYPES.get(dtype)
        loader = int8_loader = None
        if np_type is not None and not dtype.startswith("F8"):
            count = (end - start) // np.dtype(np_type).itemsize

            def loader(p=path, o=base + start, t=np_type, c=count, d=dtype):
                a = _memmap(p, o, t, c)
                return _bf16_to_f32(a) if d == "BF16" else a

            if dtype == "I8":
                int8_loader = loader
        tensors.append(Tensor(name, shape, dtype, end - start, path, loader, int8_loader))
    tensors.sort(key=lambda t: (t.file, _offset_key(header, t.name)))
    return tensors, meta


def _offset_key(header: dict, name: str) -> int:
    return header.get(name, {}).get("data_offsets", [0])[0]


# ------------------------------------------------------------------------ GGUF

# (block size in weights, bytes per block), from ggml.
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

_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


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
        n = self.read("<Q")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _GGUF_SCALARS:
            return self.read(_GGUF_SCALARS[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype = self.read("<I")
            count = self.read("<Q")
            if etype in _GGUF_SCALARS and count > 64:
                # Big arrays (token lists, scores): skip the bytes, keep the length.
                self.f.seek(struct.calcsize(_GGUF_SCALARS[etype]) * count, os.SEEK_CUR)
                return _ArrayInfo(count)
            items = [self.value(etype) for _ in range(count)]
            return _ArrayInfo(count) if count > 64 else items
        raise ModelFormatError(f"unknown GGUF value type {vtype}")


class _ArrayInfo:
    def __init__(self, count: int):
        self.count = count

    def __repr__(self):
        return f"[{self.count} items]"


def _dequant_q8_0(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    blocks = raw.reshape(-1, 34)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:].copy().view(np.int8)
    return qs, scales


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
            ttype = r.read("<I")
            offset = r.read("<Q")
            infos.append((name, tuple(reversed(dims)), ttype, offset))
        align = int(meta.get("general.alignment", 32) or 32)
        pos = f.tell()
        base = (pos + align - 1) // align * align
    tensors = []
    for name, shape, ttype, offset in infos:
        tname, block, bsize = GGML_TYPES.get(ttype, (f"type{ttype}", 0, 0))
        n = 1
        for d in shape:
            n *= d
        nbytes = n // block * bsize if block else 0
        start = base + offset
        loader = int8_loader = None
        if tname in ("F32", "F16", "F64", "I8", "I16", "I32"):
            np_type = {"F32": np.float32, "F16": np.float16, "F64": np.float64,
                       "I8": np.int8, "I16": np.int16, "I32": np.int32}[tname]

            def loader(p=path, o=start, t=np_type, c=n):
                return _memmap(p, o, t, c)

            if tname == "I8":
                int8_loader = loader
        elif tname == "BF16":
            def loader(p=path, o=start, c=n):
                return _bf16_to_f32(_memmap(p, o, np.uint16, c))
        elif tname == "Q8_0":
            def _raw(p=path, o=start, c=n // 32 * 34):
                return np.asarray(_memmap(p, o, np.uint8, c))

            def loader(raw=_raw):
                qs, scales = _dequant_q8_0(raw())
                return (qs.astype(np.float32) * scales).reshape(-1)

            def int8_loader(raw=_raw):
                return _dequant_q8_0(raw())[0].reshape(-1)
        tensors.append(Tensor(name, shape, tname, nbytes, path, loader, int8_loader))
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
    type_names = {v: k for k, v in onnx.TensorProto.DataType.items()}
    tensors = []
    for init in graph.initializer:
        shape = tuple(int(d) for d in init.dims)
        dtype = type_names.get(init.data_type, str(init.data_type))
        arr_holder = {}

        def loader(init=init, holder=arr_holder):
            if "a" not in holder:
                holder["a"] = numpy_helper.to_array(init).reshape(-1)
            a = holder["a"]
            return a if a.dtype == np.int8 else a.astype(np.float32, copy=False)

        n = 1
        for d in shape:
            n *= d
        itemsize = {"FLOAT": 4, "FLOAT16": 2, "BFLOAT16": 2, "DOUBLE": 8, "INT8": 1, "UINT8": 1,
                    "INT16": 2, "INT32": 4, "INT64": 8}.get(dtype, 4)
        tensors.append(Tensor(init.name, shape, dtype, n * itemsize, path, loader,
                              loader if dtype == "INT8" else None))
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
    tensors = []
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
        items = [(os.path.splitext(os.path.basename(path))[0], arr)]
    else:
        z = np.load(path)
        items = [(k, None) for k in z.files]
    for name, arr in items:
        if arr is None:
            arr = np.load(path)[name]
        flat = arr.reshape(-1)
        dtype = str(arr.dtype)

        def loader(a=flat):
            return a if a.dtype == np.int8 else np.asarray(a, dtype=np.float32)

        tensors.append(Tensor(name, tuple(arr.shape), dtype, arr.nbytes, path, loader,
                              loader if arr.dtype == np.int8 else None))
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
    for name, t in obj.items():
        if not hasattr(t, "shape") or not hasattr(t, "dtype"):
            continue
        dtype = str(t.dtype).replace("torch.", "")

        def loader(t=t):
            x = t.detach().reshape(-1)
            if x.dtype == torch.int8:
                return x.numpy()
            return x.float().numpy()

        tensors.append(Tensor(name, tuple(t.shape), dtype, t.numel() * t.element_size(), path,
                              loader, loader if dtype == "int8" else None))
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
        return ".pt"  # torch zip checkpoints (also .npz, handled by extension)
    if len(head) >= 9 and head[8:9] == b"{":
        return ".safetensors"
    return None


def open_model(path: str) -> Model:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise ModelFormatError(f"{path}: no such file or folder")
    if os.path.isdir(path):
        return _open_dir(path)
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
    return model


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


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
    if fmt in ("gguf", "onnx") and len(files) > 1:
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
