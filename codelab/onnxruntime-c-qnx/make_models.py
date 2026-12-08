#!/usr/bin/env python3
"""Build a small FP32 CNN and its INT8 (QDQ) version, and print the host's reference outputs
for the same input ort_hello uses: ((37 * i) % 200 - 100) / 100, computed in float32.

    python3 make_models.py
"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static

rng = np.random.default_rng(0)


def weight(name, *shape):
    return numpy_helper.from_array((rng.standard_normal(shape) * 0.3).astype(np.float32), name)


# A tiny 1-D CNN: two convolutions, global average pooling, and a 4-class linear head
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
onnx.save(model, "tiny_fp32.onnx")


class Calibration(CalibrationDataReader):
    """Representative inputs for static quantization (here: random signals)."""

    def __init__(self):
        self.data = iter([{"x": rng.standard_normal((1, 1, 256)).astype(np.float32)} for _ in range(64)])

    def get_next(self):
        return next(self.data, None)


quantize_static("tiny_fp32.onnx", "tiny_int8.onnx", Calibration(), quant_format=QuantFormat.QDQ)

i = np.arange(256)
x = (((37 * i) % 200 - 100).astype(np.float32) / np.float32(100)).reshape(1, 1, 256)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
for name in ("tiny_fp32.onnx", "tiny_int8.onnx"):
    y = ort.InferenceSession(name, opts, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    # 9 significant digits identify a float32 exactly, the same format ort_hello prints
    print(f"{name} (host onnxruntime {ort.__version__}) y:", " ".join(f"{v:.9g}" for v in y.ravel()[:8]))
