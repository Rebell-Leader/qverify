#!/usr/bin/env python3
"""The demo model: a small 1-D CNN with random weights (seed 0), as FP32 and as static INT8
in QDQ format. It tests deployment and verification, not accuracy.

  python3 qverify/models/make_tiny_cnn.py models

Writes tiny_cnn_fp32.onnx and tiny_cnn_int8.onnx (opset 17). Needs onnx and onnxruntime.
The copies committed under models/ were built with onnxruntime 1.24.4 and onnx 1.23.2.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static

out = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def weight(name, *shape):
    return numpy_helper.from_array((rng.standard_normal(shape) * 0.3).astype(np.float32), name)


# two convolutions, global average pooling and a 4-class linear head
graph = helper.make_graph(
    [helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], pads=[2, 2]),
     helper.make_node("Relu", ["c1"], ["r1"]),
     helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], pads=[2, 2]),
     helper.make_node("Relu", ["c2"], ["r2"]),
     helper.make_node("GlobalAveragePool", ["r2"], ["g"]),
     helper.make_node("Flatten", ["g"], ["f"]),
     helper.make_node("Gemm", ["f", "w3", "b3"], ["y"], transB=1)],
    "tiny_cnn",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 256])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    [weight("w1", 8, 1, 5), weight("b1", 8), weight("w2", 8, 8, 5), weight("b2", 8), weight("w3", 4, 8),
     weight("b3", 4)])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
onnx.save(model, out / "tiny_cnn_fp32.onnx")


class Calibration(CalibrationDataReader):
    """Representative inputs for static quantization (here: random signals)."""

    def __init__(self):
        self.data = iter([{"x": rng.standard_normal((1, 1, 256)).astype(np.float32)} for _ in range(64)])

    def get_next(self):
        return next(self.data, None)


quantize_static(str(out / "tiny_cnn_fp32.onnx"), str(out / "tiny_cnn_int8.onnx"), Calibration(),
                quant_format=QuantFormat.QDQ)
print(f"wrote {out}/tiny_cnn_fp32.onnx and {out}/tiny_cnn_int8.onnx")
