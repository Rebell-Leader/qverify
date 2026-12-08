#!/usr/bin/env python3
"""An Identity model over every tensor type qverify supports, plus a rank-0 and a zero-size
tensor. Run through `qverify check` to test the runner's I/O on the target.

  python3 qverify/models/make_dtype_roundtrip.py models
"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

TENSORS = [("f", TensorProto.FLOAT, [2, 3]), ("l", TensorProto.INT64, [4]), ("i", TensorProto.INT32, [2]),
           ("u", TensorProto.UINT8, [3]), ("b", TensorProto.BOOL, [2]), ("s", TensorProto.FLOAT, []),
           ("e", TensorProto.FLOAT, [0, 4])]


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/qverify/models")
    out.mkdir(parents=True, exist_ok=True)
    g = helper.make_graph([helper.make_node("Identity", [n], [f"{n}_out"]) for n, _, _ in TENSORS], "dtypes",
                          [helper.make_tensor_value_info(n, t, s) for n, t, s in TENSORS],
                          [helper.make_tensor_value_info(f"{n}_out", t, s) for n, t, s in TENSORS])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, out / "dtype_roundtrip.onnx")
    print(out / "dtype_roundtrip.onnx")


if __name__ == "__main__":
    main()
