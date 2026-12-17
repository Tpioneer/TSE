"""Reader for the specific, SHA-pinned Focus 1 v1 deployment graph."""
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch

DIGEST = "25028c1f9faf765ccab4076716b5e8a8e756cd7662babd2bc078951982df5ce4"
KINDS = "unused fbank linear conv norm gru copy softmax binary unary reduce rfft irfft where gather matmul".split()


def read_focus(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unsupported Focus model. This reader only accepts the pinned .alk.")
    blob = struct.unpack_from("<I", raw, 12)[0]
    pos = 16

    def words(n):
        nonlocal pos
        v = struct.unpack_from(f"<{n}i", raw, pos)
        pos += n * 4
        return v

    def one():
        return words(1)[0]

    def string():
        nonlocal pos
        n = one()
        s = raw[pos:pos+n].decode()
        pos += (n+3)//4*4
        return s

    def data(off, n, dtype):
        return np.frombuffer(raw, dtype=dtype, count=n, offset=blob+off)

    assert string() == "alkove-focus-1"
    weights, dtypes, plans = [], [], {}
    for _ in range(one()):
        dtype, n, off = words(3)
        if dtype == 0:
            w = data(off, n, "<f4").copy()
        elif dtype == 1:
            c, inner, scales, zeros = words(4)
            q = data(off, n, "i1").astype("f4").reshape(-1, c, inner)
            w = (q - data(zeros, c, "i1")[:, None]) * data(scales, c, "<f4")[:, None]
        elif dtype == 2:
            k, col, block, zeros, scales = words(5)
            groups = n // block
            q = data(off, n//2, "u1")
            codes = np.stack((q & 15, q >> 4), -1).reshape(groups, block).astype("f4")
            w = (codes - data(zeros, groups, "u1")[:, None]) * data(scales, groups, "<f2")[:, None]
            w = w.reshape(col, k).T
        else:
            raise ValueError(dtype)
        weights.append(torch.from_numpy(w.reshape(-1).copy()))
        dtypes.append(dtype)
    for _ in range(one()):
        name, arena = string(), one()
        ports = [(one(), string(), one(), words(one())) for _ in range(one())]
        states = [words(3) for _ in range(one())]
        assert one() == 0
        ops = [(KINDS[one()], words(one())) for _ in range(one())]
        plans[name] = dict(arena=arena, ports=ports, states=states, ops=ops)
    return dict(weights=weights, dtypes=dtypes, plans=plans, sha256=DIGEST)
