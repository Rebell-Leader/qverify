id: onnxruntime-c-qnx
title: Run ONNX Runtime Models on QNX 8.0 from C, with INT8
summary: Install QNX's onnxruntime package, cross-compile a C program against its C API, and check on the target that your INT8 model runs integer kernels, matches the host, and loads only the libraries and licenses you expect.
categories: AI & ML
tags: intermediate
platforms: QEMU, Raspberry Pi 5
published: 2026-12-08
featured: false
status: published
authors: Airat Valiev
feedback_link: https://github.com/qnx/codelabs/issues

# Run ONNX Runtime Models on QNX 8.0 from C, with INT8

## Introduction
Duration: 3:00

ONNX is the common exchange format for trained models, and QNX publishes **onnxruntime** as an apk package for QNX 8.0. This codelab takes a model from Python on your host to a C program on a QNX target. It then checks three things that "it ran" doesn't tell you:

* **The outputs match** a host reference.
* **The INT8 model runs integer kernels**, instead of quietly falling back to float math that gives nearly the same numbers.
* **You know what the process loads:** which libraries, from which packages, and under which licenses.

### What you'll learn

* How to cross-compile against onnxruntime's C API with `qcc`
* How to install onnxruntime on a QNX 8.0 target with `apk`, online or offline
* How to make a static INT8 (QDQ) model, and confirm from onnxruntime's profile that its quantized kernels run
* How to read the QNX runtime linker's `DL_DEBUG=libs` output when a binary won't start
* How to map loaded libraries to apk packages and their declared licenses

### What you'll need

* A QNX 8.0 target with SSH access. The steps were written and checked on the x86\_64 **QNX Quick Start Target Image (QSTI) under QEMU**: see [Running the QSTI on QEMU using Ubuntu](https://qnx.github.io/codelabs/setup-qsti-qemu-on-ubuntu/index.html). For a Raspberry Pi 5, read the notes in the next step.
* **QNX SDP 8.0** on a Linux host, for `qcc`: see [Get a Free Non-Commercial QNX 8.0 License](https://qnx.github.io/codelabs/get-non-commercial-qnx-license/index.html).
* Python 3 on the host, for preparing models.
* The sources used here: `ort_hello.c`, `make_models.py`, `inventory.py`, `fetch_offline_apks.sh` and `offline-apks-x86_64.txt`. Each is shown in full where it's used.

Positive
: This codelab checks correctness and what you ship. It doesn't measure performance.

## Get the onnxruntime headers on your host
Duration: 5:00

`qcc` needs onnxruntime's headers, and a library to link against. Take both from the same apk packages the target will use. An `.apk` file is a gzip tarball, so plain `tar` unpacks it.

**On the host:**

```bash
mkdir -p ~/ort-codelab && cd ~/ort-codelab
REPO=https://repo.oss.qnx.com/8.0.5/extra/x86_64
curl -fLO $REPO/onnxruntime-1.24.4-r0.apk
curl -fLO $REPO/onnxruntime-dev-1.24.4-r0.apk
mkdir -p ort-sdk
tar -xzf onnxruntime-1.24.4-r0.apk -C ort-sdk 2>/dev/null
tar -xzf onnxruntime-dev-1.24.4-r0.apk -C ort-sdk 2>/dev/null
ls ort-sdk/usr/include/onnxruntime/onnxruntime_c_api.h ort-sdk/usr/lib/libonnxruntime.so.1.24.4
```

(`2>/dev/null` hides `tar`'s notes about the apk's signature and metadata entries. The `ls` confirms the files you need were extracted.)

Negative
: **Raspberry Pi 5:** use the `aarch64` packages (`https://repo.oss.qnx.com/8.0.5/extra/aarch64`) and `-Vgcc_ntoaarch64le` in the next steps. Outputs on the Pi won't match an x86\_64 host bit for bit, because onnxruntime picks different CPU kernels; compare with a tolerance. Log in as the user your Pi image gives you. These Pi notes weren't checked on hardware for this codelab.

## Write the C program
Duration: 8:00

**On the host**, save this as `ort_hello.c`. It loads a model, reads the input's shape from the model, fills it with a fixed pattern, runs it, and prints the first outputs. Two options matter later:

* `--no-opt` turns graph optimizations off (`ORT_DISABLE_ALL`).
* `--profile PREFIX` writes onnxruntime's JSON profile, with one entry per kernel that ran.

```c
/*
 * ort_hello: run an ONNX model with the onnxruntime C API on QNX 8.0.
 *
 *   ort_hello MODEL.onnx [--no-opt] [--profile PREFIX]
 *
 * The model must have one float32 input and a float32 first output. Dynamic dimensions
 * (-1) are set to 1. Input element i is ((37 * i) % 200 - 100) / 100.0f: the host computes
 * the same float32 operations, so both sides feed identical bit patterns.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <onnxruntime_c_api.h>

static const OrtApi *ort;

/* For brevity this sample exits on the first error; a long-running service would release
 * its objects and keep going. */
static void check(OrtStatus *st)
{
    if (st) {
        fprintf(stderr, "onnxruntime error: %s\n", ort->GetErrorMessage(st));
        ort->ReleaseStatus(st);
        exit(1);
    }
}

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s MODEL.onnx [--no-opt] [--profile PREFIX]\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    if (argc < 2)
        usage(argv[0]);
    int optimize = 1;
    const char *profile = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--no-opt"))
            optimize = 0;
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc)
            profile = argv[++i];
        else
            usage(argv[0]);
    }

    ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!ort) {
        fprintf(stderr, "this onnxruntime is older than the headers used to build %s\n", argv[0]);
        return 1;
    }
    printf("onnxruntime %s\n", OrtGetApiBase()->GetVersionString());

    OrtEnv *env;
    check(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "hello", &env));
    OrtSessionOptions *opts;
    check(ort->CreateSessionOptions(&opts));
    check(ort->SetIntraOpNumThreads(opts, 1)); /* one thread: predictable CPU use beside other work */
    check(ort->SetSessionGraphOptimizationLevel(opts, optimize ? ORT_ENABLE_ALL : ORT_DISABLE_ALL));
    if (profile)
        check(ort->EnableProfiling(opts, profile));
    OrtSession *session;
    check(ort->CreateSession(env, argv[1], opts, &session));

    /* One float32 input; read its name and shape from the model */
    size_t n_in;
    check(ort->SessionGetInputCount(session, &n_in));
    if (n_in != 1) {
        fprintf(stderr, "this sample handles models with exactly one input (this one has %zu)\n", n_in);
        return 1;
    }
    OrtAllocator *alloc;
    check(ort->GetAllocatorWithDefaultOptions(&alloc));
    char *in_name, *out_name;
    check(ort->SessionGetInputName(session, 0, alloc, &in_name));
    check(ort->SessionGetOutputName(session, 0, alloc, &out_name));
    OrtTypeInfo *ti;
    check(ort->SessionGetInputTypeInfo(session, 0, &ti));
    const OrtTensorTypeAndShapeInfo *tsi;
    check(ort->CastTypeInfoToTensorInfo(ti, &tsi));
    if (!tsi) {
        fprintf(stderr, "input 0 is not a tensor\n");
        return 1;
    }
    ONNXTensorElementDataType in_type;
    check(ort->GetTensorElementType(tsi, &in_type));
    size_t ndim;
    check(ort->GetDimensionsCount(tsi, &ndim));
    int64_t dims[8];
    if (in_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || ndim > 8) {
        fprintf(stderr, "this sample needs a float32 input of rank <= 8\n");
        return 1;
    }
    check(ort->GetDimensions(tsi, dims, ndim));
    ort->ReleaseTypeInfo(ti);
    size_t count = 1;
    for (size_t d = 0; d < ndim; d++) {
        if (dims[d] < 0)
            dims[d] = 1; /* dynamic dimension; a fixed 0 stays 0 */
        if (dims[d] > 0 && count > SIZE_MAX / sizeof(float) / (size_t)dims[d]) {
            fprintf(stderr, "input is too large\n");
            return 1;
        }
        count *= (size_t)dims[d];
    }

    float *x = malloc(count ? count * sizeof *x : 1);
    if (!x) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (size_t i = 0; i < count; i++)
        x[i] = (float)((int)((37 * i) % 200) - 100) / 100.0f;

    OrtMemoryInfo *mem;
    check(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    OrtValue *input = NULL, *output = NULL;
    check(ort->CreateTensorWithDataAsOrtValue(mem, x, count * sizeof *x, dims, ndim,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input));
    const char *in_names[] = {in_name}, *out_names[] = {out_name};
    check(ort->Run(session, NULL, in_names, (const OrtValue *const *)&input, 1, out_names, 1, &output));

    OrtTensorTypeAndShapeInfo *oi;
    check(ort->GetTensorTypeAndShape(output, &oi));
    ONNXTensorElementDataType out_type;
    check(ort->GetTensorElementType(oi, &out_type));
    size_t n;
    check(ort->GetTensorShapeElementCount(oi, &n));
    ort->ReleaseTensorTypeAndShapeInfo(oi);
    if (out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fprintf(stderr, "this sample prints float32 outputs only\n");
        return 1;
    }
    float *y;
    check(ort->GetTensorMutableData(output, (void **)&y));
    printf("%s:", out_name); /* 9 significant digits identify a float32 exactly */
    for (size_t i = 0; i < n && i < 8; i++)
        printf(" %.9g", y[i]);
    printf("%s\n", n > 8 ? " ..." : "");

    if (profile) {
        char *file;
        check(ort->SessionEndProfiling(session, alloc, &file));
        printf("profile written to %s\n", file);
        alloc->Free(alloc, file);
    }
    ort->ReleaseValue(output);
    ort->ReleaseValue(input);
    ort->ReleaseMemoryInfo(mem);
    alloc->Free(alloc, in_name);
    alloc->Free(alloc, out_name);
    ort->ReleaseSession(session);
    ort->ReleaseSessionOptions(opts);
    ort->ReleaseEnv(env);
    free(x);
    return 0;
}
```

The program is plain C, so it doesn't add a second C++ runtime next to the one onnxruntime already uses. It prints 9 significant digits, which is enough to identify a float32 value exactly.

## Cross-compile with qcc
Duration: 3:00

**On the host:**

```bash
source ~/qnx800/qnxsdp-env.sh
qcc -Vgcc_ntox86_64 -O2 -Wall -o ort_hello ort_hello.c \
    -I ort-sdk/usr/include/onnxruntime -L ort-sdk/usr/lib -lonnxruntime \
    -Wl,--allow-shlib-undefined
file ort_hello
```

`libonnxruntime.so` depends on many other libraries (abseil, protobuf, onnx, re2 and more) that aren't on your host. `--allow-shlib-undefined` tells the linker they only need to exist on the target, and the install step puts them there.

## Make an FP32 and an INT8 model
Duration: 8:00

**On the host**, create a Python environment with the **same** onnxruntime version as the target:

```bash
python3 -m venv venv && . venv/bin/activate
pip install onnxruntime==1.24.4 onnx numpy
```

Save this as `make_models.py`. It builds a tiny 1-D CNN, quantizes it statically to INT8 in QDQ format, and prints the host's outputs for the same input `ort_hello` uses:

```python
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
```

```bash
python make_models.py
```

```
tiny_fp32.onnx (host onnxruntime 1.24.4) y: -0.228338271 -0.279060394 0.329705507 -0.0107233822
tiny_int8.onnx (host onnxruntime 1.24.4) y: -0.230353639 -0.274531037 0.331330568 -0.00946658757
```

These are your **host reference values**. Copy the program and the models to the target. Here the target's address is `qnx-target`. Log in as the QSTI's default user, `qnxuser` (password `qnxuser`); its SSH server refuses root logins:

```bash
scp ort_hello tiny_fp32.onnx tiny_int8.onnx qnxuser@qnx-target:
```

## First run: a missing library
Duration: 5:00

**On the target:**

```sh
./ort_hello tiny_fp32.onnx
```

The loader stops with `ldd:FATAL: Could not load library libonnxruntime.so.1`. The program is fine; the runtime isn't installed yet. The QNX runtime linker explains every load failure if you set `DL_DEBUG=libs`:

```sh
DL_DEBUG=libs ./ort_hello tiny_fp32.onnx 2>&1 | grep -E "libonnxruntime|FATAL"
```

The output shows the library it's looking for, every directory it searched (for example `/proc/boot`, `/system/lib`) and why each one failed. Whenever a deployed binary won't start, this is the first thing to try.

## Install onnxruntime with apk
Duration: 6:00

The Quick Start image comes with `apk`; `cat /etc/apk/repositories` shows QNX's repositories. Installing packages needs root: on the QSTI, `qnxuser` may use `sudo`, which asks for the password.

**Online install.** Pin the version to the one you compiled against:

```sh
sudo apk update
sudo apk add onnxruntime=1.24.4-r0
```

**Offline install**, for example on a lab network without internet access. On the host, download the exact files listed in `offline-apks-x86_64.txt` and check their SHA-256 sums with `fetch_offline_apks.sh`, then copy them to the target. The list is for the x86\_64 QSTI and leaves out packages that image already has. For another image, build your own list, for instance with `apk fetch --recursive` on a connected target.

```bash
sh fetch_offline_apks.sh offline-apks-x86_64.txt apks
scp -r apks qnxuser@qnx-target:
```

```sh
sudo apk add --no-network apks/*.apk
```

`fetch_offline_apks.sh`:

```sh
#!/bin/sh
# Download and verify the apk files for an offline `apk add` of onnxruntime 1.24.4.
#   sh fetch_offline_apks.sh offline-apks-x86_64.txt apks
# Each line of the list is "<url> <sha256>". The list matches the x86_64 QNX 8.0 Quick Start
# image used in the codelab; packages that image already has are not in it.
set -eu
list=$1
dir=${2:-apks}
mkdir -p "$dir"
while read -r url sum; do
    [ -n "$url" ] || continue
    f="$dir/${url##*/}"
    [ -f "$f" ] || curl -fsSL -o "$f" "$url"
    echo "$sum  $f" | sha256sum -c --quiet - || { echo "checksum mismatch: $f" >&2; exit 1; }
done < "$list"
echo "$(ls "$dir"/*.apk | wc -l) apk files verified in $dir/"
```

Either way, apk resolves the dependencies and lists each package it installs.

Positive
: apk installs everything the package *declares*, and that can include build-time packages such as headers or a code generator. The running process loads fewer. The last steps show exactly which.

## Run and compare with the host
Duration: 4:00

**On the target:**

```sh
./ort_hello tiny_fp32.onnx 2>stderr.log
./ort_hello tiny_int8.onnx 2>>stderr.log
```

Each run prints the onnxruntime version and a `y:` line. On an x86\_64 target, the nine-digit values should be **identical** to your host reference values: same onnxruntime version, same input bits, same CPU kernels. If they differ, check the onnxruntime versions first.

Negative
: Keep stderr in a file rather than discarding it. onnxruntime may print start-up warnings there, and it's where real errors go. If you deploy to a different architecture than your host, compare with a tolerance (for example `abs(target - host) <= 1e-5 + 1e-4 * abs(host)`) instead of exact digits.

## Check that INT8 really runs integer kernels
Duration: 8:00

A quantized model can silently run as float math. If onnxruntime doesn't use its integer kernels, it executes the `DequantizeLinear` → float `Conv` → `QuantizeLinear` chain instead, and the outputs barely change. Only the list of kernels that actually ran tells you which happened.

**On the target**, run the INT8 model with the profiler on, then summarize the profile that `ort_hello` reports:

```sh
./ort_hello tiny_int8.onnx --profile prof 2>>stderr.log | tee run.txt
PROF=$(sed -n 's/^profile written to //p' run.txt)
python3 -c "import json,sys,collections; ev=json.load(open(sys.argv[1])); print(collections.Counter((e['args']['op_name'], e['args'].get('provider','')) for e in ev if e.get('cat')=='Node'))" "$PROF"
```

Among the kernels you should see **`QLinearConv`** and **`QGemm`** on `CPUExecutionProvider`. Those are integer kernels: the INT8 model runs as INT8.

Now switch graph optimizations off. This is a common side effect of copy-pasted session options:

```sh
./ort_hello tiny_int8.onnx --no-opt --profile prof 2>>stderr.log | tee run.txt
PROF=$(sed -n 's/^profile written to //p' run.txt)
python3 -c "import json,sys,collections; ev=json.load(open(sys.argv[1])); print(collections.Counter((e['args']['op_name'], e['args'].get('provider','')) for e in ev if e.get('cat')=='Node'))" "$PROF"
```

The `y:` values are the same as before, but the compute kernels are now float `Conv` and `Gemm`, plus many `DequantizeLinear`/`QuantizeLinear` steps. A smoke test can't tell these two runs apart; the profile can.

## See what your process loads, and under which licenses
Duration: 6:00

**On the target**, save this as `inventory.py`. It reads the loader's debug output, asks apk which package owns each loaded library, and lists the declared licenses:

```python
#!/usr/bin/env python3
"""List what a process loads on a QNX 8.0 target: each library, the apk package that owns it,
and that package's declared license. Run on the target with the QNX loader's debug output:

    DL_DEBUG=libs ./ort_hello tiny_fp32.onnx 2>&1 >/dev/null | python3 inventory.py

Packages whose license isn't made only of the ids in ALLOW are listed under "review".
Libraries no apk package owns (for example the boot image in /proc/boot) are listed too.
"""
import json
import re
import subprocess
import sys

ALLOW = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "Zlib", "ICU", "ISC", "BSL-1.0"}

paths = sorted(set(re.findall(r"loaded from: (\S+)", sys.stdin.read())))
owners = {}
for p in paths:
    out = subprocess.run(["apk", "info", "-W", p], capture_output=True, text=True).stdout
    m = re.search(r" is owned by (\S+)", out)
    owners[p] = m.group(1) if m else None

packages = sorted({o for o in owners.values() if o})
names = sorted({p.rsplit("-", 2)[0] for p in packages})  # name-version-rN -> name
records = json.loads(subprocess.run(["apk", "query", "--installed", "--format", "json", "--fields",
                                     "name,version,license", *names],
                                    capture_output=True, text=True).stdout or "[]")
license_of = {f'{r["name"]}-{r["version"]}': r.get("license", "") for r in records}

review = []
for pkg in packages:
    lic = license_of.get(pkg, "")
    ids = {t for t in re.split(r"[\s()]+", lic) if t and t not in {"AND", "OR", "WITH"}}
    if not ids or not ids <= ALLOW:
        review.append((pkg, lic or "(no license field)"))

print(f"{len(paths)} libraries loaded, owned by {len(packages)} apk packages")
print("review:")
for pkg, lic in review:
    print(f"  {pkg}: {lic}")
print("not owned by any apk package:")
for p, o in owners.items():
    if o is None:
        print(f"  {p}")
```

```sh
DL_DEBUG=libs ./ort_hello tiny_fp32.onnx 2>&1 >/dev/null | python3 inventory.py
```

It prints how many libraries the process loads and from how many packages. It then lists:
* **review:** packages whose declared license isn't made only of `MIT`, `Apache-2.0`, BSD, `Zlib`, `ICU`, `ISC` or `BSL-1.0`
* libraries that no apk package owns, such as the boot image's libraries in `/proc/boot`

Negative
: apk's license field is declared per package, and it can cover more than the library you load. GNU libiconv, for example, declares `GPL-3.0-only LGPL-2.1-only`: upstream, the library is LGPL-2.1 and the `iconv` command-line tool is GPL-3.0. A `LicenseRef-…` entry points to terms outside SPDX, such as your QNX license. Check which component you actually ship before drawing conclusions. This codelab isn't legal advice.

## Optional: a real model
Duration: 6:00

`ort_hello` runs any model with one float32 input. Try MobileNetV2 from the ONNX Model Zoo (Apache-2.0), already quantized to QDQ INT8.

**On the host:**

```bash
curl -fLO https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12-qdq.onnx
sha256sum mobilenetv2-12-qdq.onnx   # 41a36090dafe98f4ad8f9b7fe0b218c56ac3c031e547f0367c30655d2702bffe
python - <<'EOF'
import numpy as np, onnxruntime as ort
i = np.arange(3 * 224 * 224)
x = (((37 * i) % 200 - 100).astype(np.float32) / np.float32(100)).reshape(1, 3, 224, 224)
o = ort.SessionOptions(); o.intra_op_num_threads = 1
y = ort.InferenceSession("mobilenetv2-12-qdq.onnx", o, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
print("output:", " ".join(f"{v:.9g}" for v in y.ravel()[:8]), "...")
EOF
scp mobilenetv2-12-qdq.onnx qnxuser@qnx-target:
```

```
output: -3.6511972 -1.11564612 -2.92778349 -3.91052365 -1.75686944 -0.460053325 -0.821381092 -0.494303197 ...
```

**On the target:**

```sh
./ort_hello mobilenetv2-12-qdq.onnx --profile prof 2>>stderr.log | tee run.txt
PROF=$(sed -n 's/^profile written to //p' run.txt)
python3 -c "import json,sys,collections; ev=json.load(open(sys.argv[1])); print(collections.Counter((e['args']['op_name'], e['args'].get('provider','')) for e in ev if e.get('cat')=='Node'))" "$PROF"
```

Compare the `output:` line with the host's, and look for `QLinearConv` throughout the network in the profile summary.

## Summary
Duration: 2:00

You:

* cross-compiled a C program against onnxruntime's C API with `qcc`
* installed onnxruntime on QNX 8.0 with `apk`, online or from a verified offline set
* used `DL_DEBUG=libs` to diagnose a missing library
* matched the target's outputs to a host reference
* confirmed from the profile that the INT8 model runs integer kernels, and saw how disabling optimizations silently turns it back into float math
* listed the libraries and licenses your process depends on

### Next steps

* Use your own model: `ort_hello` handles any model with one float32 input.
* Automate these checks for every model release: the `qverify` tool in this project's repository runs them on a cold-booted QNX target and writes a pass/fail report.
