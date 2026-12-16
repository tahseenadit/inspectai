"""An example codec for `inspectai model PATH --codec examples/models/my_codec.py`.

Replace encode/decode with your own. inspectai passes the first N weights of the
model as an int8 NumPy array, times decode() several times, checks that the
result matches exactly and reports size, bits per weight and weights per second.
"""

import struct

import numpy as np

name = "delta + zlib (example)"
description = "differences between neighbouring weights, then zlib"


def encode(q: np.ndarray) -> bytes:
    import zlib

    delta = np.diff(q.astype(np.int16), prepend=np.int16(0)).astype(np.int8)  # wraps, undone in decode
    return struct.pack("<I", q.size) + zlib.compress(delta.tobytes(), 6)


def decode(data: bytes, n: int) -> np.ndarray:
    import zlib

    delta = np.frombuffer(zlib.decompress(data[4:]), dtype=np.int8)
    return np.cumsum(delta, dtype=np.int64).astype(np.int8)  # int8 wrap-around restores the values


def metadata_bytes(data: bytes) -> int:
    return 4  # the length header
