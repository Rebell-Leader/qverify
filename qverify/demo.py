#!/usr/bin/env python3
"""qverify's acceptance demo: five checks on one cold-booted QNX 8.0 guest, each through the
public CLI, each with a known right answer. It needs nothing beyond this repository's own
models (random weights; they test deployment, not accuracy).

  python3 qverify/demo.py [--out build/demo] [--ip GUEST]

  1  deploy         INT8 CNN (QDQ)                      PASS: integer kernels, outputs equal to the host
  2  silent-float   same model, optimizations disabled  FAIL: outputs still equal, but float kernels ran
  3  missing-lib    same model, libre2 left out         FAIL: names the SONAME and the apk that supplies it
  4  license        same model, deny GPL-3.0*           FAIL: flags libiconv, loaded from the target image
  5  transformer    INT8 transformer, int64 token ids   PASS

Exit code 0 means every case gave its expected verdict, for the expected reason.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import qverify as qv  # noqa: E402

CNN, FORMER = ROOT / "models/tiny_cnn_int8.onnx", ROOT / "models/tinyformer_int8dyn.onnx"
OMIT = "libre2.so.11"
CASES = [  # name, title, model, extra CLI arguments, expected exit code
    ("deploy", "A quantized CNN, deployed correctly", CNN, ["--require-quantized"], 0),
    ("silent-float", "The same model with graph optimizations disabled", CNN,
     ["--require-quantized", "--opt", "disable"], 1),
    ("missing-lib", f"The same model with {OMIT} left out of the bundle", CNN, ["--omit", OMIT], 1),
    ("license", "The same model under a license policy: deny GPL-3.0*", CNN, ["--deny", "GPL-3.0*"], 1),
    ("transformer", "A quantized transformer with int64 token ids", FORMER,
     ["--require-quantized", "--int-high", "1000"], 0),
]


def failing(v):
    return sorted(k for k, c in v.get("checks", {}).items() if not c["pass"])


def reason_ok(name, v):
    """Is the verdict right for the right reason?"""
    c = v.get("checks", {})
    if name in ("deploy", "transformer"):
        return v["pass"] and bool(c["quantized_execution"]["integer_kernels"]) and c["parity"]["pass"]
    if name == "silent-float":
        q = c["quantized_execution"]
        return failing(v) == ["quantized_execution"] and c["parity"]["pass"] and not q["integer_kernels"]
    if name == "missing-lib":
        return any(m["soname"] == OMIT and str(m["supplied_by"]).startswith("re2-") for m in c["loader"]["missing"])
    if name == "license":
        lp = c["license_policy"]
        source = {p["package"]: p.get("source", "") for p in lp["packages"]}
        return (failing(v) == ["license_policy"] and [f["package"].split("-")[0] for f in lp["flags"]] == ["libiconv"]
                and source[lp["flags"][0]["package"]].startswith("image"))
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "build/demo")
    ap.add_argument("--ip", help="use an already booted guest instead of cold-booting one")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between cases (for recordings)")
    ap.add_argument("--clear", action="store_true", help="clear the screen before each case (for recordings)")
    a = ap.parse_args()
    color = sys.stdout.isatty() or bool(os.environ.get("FORCE_COLOR"))
    paint = (lambda code, t: f"\033[{code}m{t}\033[0m") if color else (lambda code, t: t)
    a.out.mkdir(parents=True, exist_ok=True)
    slot = lock = None
    try:
        if a.ip:
            ip = a.ip
        else:
            slot, lock = qv.acquire_slot()
            print(f"Cold-booting a QNX 8.0 guest from the prepared base image (QEMU slot {slot}) ...", flush=True)
            qv.qnxvm.start(slot, qv.qnxvm.BASE, snapshot=True)
            ip = qv.qnxvm.wait_ssh(slot)[0]
        print("Target: " + paint("1", qv.ssh_ok(ip, "uname -a").stdout.strip()), flush=True)
        results = []
        for i, (name, title, model, extra, want) in enumerate(CASES, 1):
            time.sleep(a.pause)
            cmd = ["qverify", "check", "--model", str(model.relative_to(ROOT)), "--random-inputs", "0", *extra]
            print(("\033[2J\033[H" if a.clear else "\n") + paint("1;36", f"== {i}/{len(CASES)}  {title}"))
            print(paint("2", "$ " + " ".join(cmd)), flush=True)
            out = a.out / name
            r = subprocess.run([sys.executable, str(HERE / "qverify.py"), *cmd[1:], "--ip", ip, "--out", str(out),
                                "--model", str(model)], env={**os.environ, **({"FORCE_COLOR": "1"} if color else {})})
            v = json.loads((out / "verdict.json").read_text())
            try:
                good = r.returncode == want and "error" not in v and reason_ok(name, v)
            except (KeyError, IndexError):  # a check that never ran: not the expected reason
                good = False
            results.append({"case": name, "expected_exit": want, "exit": r.returncode, "failing_checks": failing(v),
                            "as_expected": good})
    finally:
        if slot is not None:
            qv.qnxvm.stop(slot)
        if lock:
            lock.close()
    time.sleep(a.pause)
    print(("\033[2J\033[H" if a.clear else "\n") + paint("1", "Demo summary") + " (expected verdicts are the point: three of these must FAIL)")
    for r in results:
        verdict = "PASS" if r["exit"] == 0 else "FAIL" if r["exit"] == 1 else "ERROR"
        mark = paint("1;32", "as expected") if r["as_expected"] else paint("1;31", "UNEXPECTED")
        why = ", ".join(x.replace("_", " ") for x in r["failing_checks"]) or "-"
        print(f"  {r['case']:<13} verdict {verdict:<5} failing: {why:<22} {mark}")
    ok = len(results) == len(CASES) and all(r["as_expected"] for r in results)
    (a.out / "demo_result.json").write_text(json.dumps({"pass": ok, "cases": results}, indent=2) + "\n")
    print("\nDEMO: " + (paint("1;32", "PASS") if ok else paint("1;31", "FAIL")) + f"   reports: {a.out}/<case>/report.html")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
