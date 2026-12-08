#!/usr/bin/env python3
"""A small transformer with int64 token-id inputs (the Stage 2 "third model family").
Random weights (seed 0): it tests deployment and verification, not accuracy.

  python3 qverify/models/make_tinyformer.py models    (needs torch, onnx, onnxruntime)

Writes tinyformer_fp32.onnx (opset 17) and tinyformer_int8dyn.onnx (onnxruntime dynamic
quantization: integer MatMuls with weights quantized offline and activations at run time).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

VOCAB, SEQ, DIM, CLASSES = 1000, 32, 64, 4


class TinyFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, DIM)
        self.pos = nn.Parameter(torch.randn(1, SEQ, DIM) * 0.02)
        layer = nn.TransformerEncoderLayer(DIM, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(DIM, CLASSES)

    def forward(self, ids):
        return self.head(self.enc(self.emb(ids) + self.pos).mean(1))


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/qverify/models")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    m = TinyFormer().eval()
    fp32 = out / "tinyformer_fp32.onnx"
    torch.onnx.export(m, (torch.zeros(1, SEQ, dtype=torch.int64),), str(fp32), input_names=["ids"],
                      output_names=["logits"], dynamic_axes={"ids": {0: "n"}, "logits": {0: "n"}},
                      opset_version=17, dynamo=False)
    int8 = out / "tinyformer_int8dyn.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    print(fp32, fp32.stat().st_size, int8, int8.stat().st_size)


if __name__ == "__main__":
    main()
