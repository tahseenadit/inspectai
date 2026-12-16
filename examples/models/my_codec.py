"""An example codec for `inspectai model PATH --codec examples/models/my_codec.py`.

Replace encode/decode with your own. inspectai passes the model's first N weights
of its main storage type: int8 codes if the model stores int8 codes (Q8_0, I8),
otherwise the decoded float32 values. It times decode(), checks that the result
matches exactly, and reports size, bits per weight and weights per second.
"""

import struct
import zlib

import numpy as np

name = "byte-shuffle + zlib (example)"
description = "groups the 1st, 2nd, ... byte of every weight together, then zlib"


def encode(x: np.ndarray) -> bytes:
    x = np.ascontiguousarray(x)
    width = x.dtype.itemsize
    shuffled = x.view(np.uint8).reshape(-1, width).T.tobytes()
    return struct.pack("<2sB", x.dtype.str[1:].encode().ljust(2), width) + zlib.compress(shuffled, 6)


def decode(data: bytes, n: int) -> np.ndarray:
    code, width = struct.unpack_from("<2sB", data)
    planes = np.frombuffer(zlib.decompress(data[3:]), dtype=np.uint8).reshape(width, n)
    return np.ascontiguousarray(planes.T).view(np.dtype(code.decode().strip())).reshape(-1)


def metadata_bytes(data: bytes) -> int:
    return 3  # the type header
