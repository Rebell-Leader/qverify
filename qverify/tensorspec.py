"""Tensor directories shared by qv_run (on the target), reference.py and qverify.py.

A directory holds spec.txt, with one line per tensor:
    <name> <type> <ndim> <d0> ... <dn-1> <file>
where <type> is f32, i64, i32, u8 or bool and <file> holds raw little-endian data.
Only numpy is needed, so this also runs in the minimal reference venv.
"""
from pathlib import Path

import numpy as np

DTYPES = {"f32": np.dtype("<f4"), "i64": np.dtype("<i8"), "i32": np.dtype("<i4"), "u8": np.dtype("u1"),
          "bool": np.dtype("?")}
BY_NUMPY = {np.dtype(v).newbyteorder("="): k for k, v in DTYPES.items()}


def read_spec(d):
    d, tensors = Path(d), {}
    for line in (d / "spec.txt").read_text().splitlines():
        f = line.split()
        if not f:
            continue
        name, typ, ndim = f[0], f[1], int(f[2])
        if name in tensors:
            raise ValueError(f"duplicate tensor name {name} in {d}")
        if typ not in DTYPES:
            raise ValueError(f"unsupported dtype {typ} for {name} in {d}")
        dims = [int(x) for x in f[3:3 + ndim]]
        tensors[name] = np.fromfile(d / f[3 + ndim], dtype=DTYPES[typ]).reshape(dims)
    return tensors


def write_spec(d, tensors, stem="t"):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (name, arr) in enumerate(tensors.items()):
        arr = np.asarray(arr)
        typ = BY_NUMPY.get(arr.dtype.newbyteorder("="))
        if typ is None:
            raise ValueError(f"{name}: dtype {arr.dtype} is not supported (f32, i64, i32, u8, bool)")
        arr = np.asarray(arr, dtype=DTYPES[typ]).copy(order="C")  # keeps rank 0 (ascontiguousarray would not)
        arr.tofile(d / f"{stem}{i}.bin")
        lines.append(" ".join([name, typ, str(arr.ndim), *map(str, arr.shape), f"{stem}{i}.bin"]))
    (d / "spec.txt").write_text("\n".join(lines) + "\n")
