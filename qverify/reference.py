#!/usr/bin/env python3
"""Host reference for qverify: run a model with the host onnxruntime (pinned to the target's
version, e.g. ~/ort124-venv for 1.24.4) using the same session options as qv_run.

  ~/ort124-venv/bin/python qverify/reference.py --model M --in DIR --out DIR --opt all|disable [--threads 1]
"""
import argparse
import json

import onnxruntime as ort

from tensorspec import read_spec, write_spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt", choices=["all", "disable"], default="all")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if a.opt == "all"
                                   else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    write_spec(a.out, dict(zip(names, s.run(names, read_spec(a.inp)))), stem="out")
    print(json.dumps({"onnxruntime": ort.__version__, "opt": a.opt, "outputs": names}))


if __name__ == "__main__":
    main()
