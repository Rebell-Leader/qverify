# qverify

**An on-target release check for ONNX models on QNX 8.0.** One command boots a clean QNX guest, runs your model there, and tells you whether what ran is what you meant to ship.

QNX Global Hackathon 2026 entry · category: Developer Tooling & Host Tools · companion codelab: [Run ONNX Runtime models on QNX 8.0 from C, with INT8](codelab/onnxruntime-c-qnx/onnxruntime-c-qnx.md)

## The problem

Getting an ONNX model to *run* on QNX 8.0 is now a package install: QNX publishes onnxruntime as an apk. A model that runs still leaves four release questions open, and a smoke test answers none of them:

| Question | Why "it ran" doesn't answer it |
| --- | --- |
| **Did the INT8 model run integer kernels?** | A quantized model can silently execute as float math and produce the same outputs. |
| **Do the target's outputs match the host's?** | You need a reference from the same onnxruntime version and the same inputs. |
| **What did the process load, and from where?** | onnxruntime pulls in about a hundred shared libraries. Some come from your bundle and some from the target image. |
| **If it doesn't start, what is missing?** | The loader names a SONAME. You need the package that supplies it. |

**Who it is for:** an engineer or a CI job that has to sign off a model for a QNX target. Today that sign-off is a smoke test plus manual digging through loader output and package lists. With qverify it is one command with an exit code, run on every model or image change.

qverify answers the four questions with evidence taken on the target: the QNX runtime linker's `DL_DEBUG=libs` trace, onnxruntime's kernel profile, sha256 digests of every loaded library computed on the guest, and the target's own apk database.

## What it looks like

A quantized CNN, deployed correctly:

```
$ qverify check --model models/tiny_cnn_int8.onnx --random-inputs 0 --require-quantized
qverify: tiny_cnn_int8.onnx on QNX qnxqemu 8.0.0 2026/06/05-16:26:03EDT x86pc x86_64
         graph optimizations: all

  PASS  loader               all libraries resolved
  PASS  run                  rc 0
  PASS  provenance           98 loaded: 86 bundled, 12 from the image; 0 without a digest; 0
                             unexpected
  PASS  parity               max abs diff 0 (atol 1e-05, rtol 0.0001)
  PASS  quantized execution  integer kernels executed; no unexplained float fallback (QGemm ×1,
                             QLinearConv ×2, QLinearGlobalAveragePool ×1)
  PASS  license policy       0 flagged of 90 packages; 4 image libraries unidentified
  PASS  runtime version      host reference 1.24.4, target 1.24.4

VERDICT: PASS   report: build/demo/deploy/report.md
```

The same model with graph optimizations disabled. It still runs, and its outputs still equal the host's, so a smoke test passes. qverify fails it:

```
  PASS  parity               max abs diff 0 (atol 1e-05, rtol 0.0001)
  FAIL  quantized execution  no integer kernels executed: the quantized model ran as float math
                             (Conv ×2, Gemm ×1)

Fix:
  - The quantized model ran as float math. Check that graph optimizations are enabled
    (ORT_ENABLE_ALL/EXTENDED) and that the QDQ pattern is supported on the CPU provider.

VERDICT: FAIL
```

![qverify failing a silently de-quantized model on a QNX 8.0 guest](docs/img/silent-float.png)

A library left out of the bundle. The QNX loader says `Could not load library libre2.so.11`; qverify adds the package:

```
  FAIL  loader               missing libre2.so.11 (re2-2025.11.05-r0)

Fix:
  - libre2.so.11 is missing on the target: add re2-2025.11.05-r0 to the bundle or install it on the
    image.
```

Each check also writes `report.md`, a self-contained `report.html` and `verdict.json`; [docs/sample-report/](docs/sample-report/) has the three files from the failing run above. 

![The HTML report for the same failing run](docs/img/report.png)

The exit code is **0** for pass, **1** when a check failed, and **2** when the check itself could not run, so it drops into CI as a gate.

## How it works

```
 host (Linux, dev container)                         target (QNX 8.0, QEMU guest)
 ───────────────────────────                         ────────────────────────────
 inputs from the model's signature
 reference outputs, onnxruntime 1.24.4
 probe  ───────────────── ssh ─────────────────────▶ list the image's own libraries
 bundle: DT_NEEDED closure of qv_run + onnxruntime,
         from QNX's apks, minus what the image has;
         manifest with sha256, package, license
 run    ───────────────── scp ─────────────────────▶ DL_DEBUG=libs qv_run --profile …
                                                     sha256 of every loaded library
                                                     apk info -W for image libraries
 verify ◀──────────────── scp ─────────────────────  outputs, loader log, kernel profile
 report.md · report.html · verdict.json · exit code
```

| Check | Passes when |
| --- | --- |
| loader | No SONAME is missing. A missing one is reported with the apk that supplies it, before boot (preflight) and from the target's loader log. |
| run | The runner exits 0. onnxruntime errors and deaths by signal are reported here, separately from loader failures. |
| provenance | Every loaded library is either a bundled file whose on-target sha256 equals its manifest entry, or an image library at a path the probe recorded. Nothing is loaded from two places, and every library of the computed closure appears in the loader trace. |
| parity | Integer and bool outputs equal the host's exactly. Float outputs satisfy `\|Δ\| ≤ 1e-5 + 1e-4·\|host\|`. |
| quantized execution | The model declares quantization, integer kernels ran on the CPU provider, no quantized node ran as a float kernel under its own name, and no more float compute kernels ran than the graph has nodes outside QDQ pairs. |
| license policy | No loaded package's declared license expression (SPDX `AND`/`OR`/`WITH`) needs a denied id. This covers bundled packages and image libraries the target's apk database identifies. |
| runtime version | The host reference and the target report the same onnxruntime version. |

The on-target runner, [`qverify/runner/qv_run.c`](qverify/runner/qv_run.c), is about 250 lines of C against the onnxruntime C API, cross-built with `qcc`. Everything else runs on the host. [docs/DESIGN.md](docs/DESIGN.md) has the details and the limits.

## Quick start

| Tested with | |
| --- | --- |
| Toolchain | QNX SDP 8.0, `qcc` 12.2.0, `-Vgcc_ntox86_64` |
| Target | x86-64 QNX 8.0 Quick Start Target Image (`com.qnx.qnx800.quickstart.qemu`, the 2026-09-02 release; `uname`: QNX 8.0.0, built 2026/06/05) |
| Virtual machine | QEMU 10.2.1 with KVM, `-cpu host`, 4 vCPUs, 2 GB RAM, `-snapshot` |
| Host | Ubuntu 24.04 in the [`devenv/`](devenv/README.md) container, on an x86-64 Linux machine with `/dev/kvm` |
| Runtime | QNX's `onnxruntime-1.24.4-r0` package from `repo.oss.qnx.com/8.0.5/extra` |

**1. Get a QNX environment.** You need a free [QNX Everywhere](https://qnx.software/en/developers/get-started/qnx-everywhere) license, the QNX Software Center installer for Linux from your myQNX account, QNX SDP 8.0 and the QEMU Quick Start image. The [`devenv/`](devenv/README.md) container provides a suitable host without changing your machine, and its README walks through installing the QNX software into it under your own license and unpacking the image.

**2. Prepare qverify,** inside the container, with `qnxsdp-env.sh` sourced:

```bash
python3 -m venv ~/qv-venv && ~/qv-venv/bin/pip install -r requirements.txt
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519
python3 qverify/qnxvm.py prepare   # one-time: a base disk with key-only root SSH, from the stock image
make setup                         # QNX's onnxruntime apks and their library closure, sha256-pinned
make qverify                       # cross-build the on-target runner with qcc
make qverify-test                  # host-side unit tests, no target needed
export PATH="$PWD/bin:$PATH"       # the qverify launcher
```

`make setup` downloads 90 packages (about 20 MB) from `repo.oss.qnx.com` and checks each against a pinned sha256. `prepare` treats the shipped image as read-only: it copies the disk, installs your public key over the serial console, and every later boot uses `-snapshot`, so each check starts from the same disk state.

**3. Run the acceptance demo:**

```bash
make demo
```

It cold-boots one guest and runs five checks through the public CLI. Three of them are meant to fail, each for one specific reason:

| Case | Setup | Expected |
| --- | --- | --- |
| deploy | INT8 CNN (QDQ) | PASS: integer kernels, outputs equal to the host |
| silent-float | the same model, optimizations disabled | FAIL on quantized execution only; parity still passes |
| missing-lib | the same model, `libre2.so.11` left out | FAIL on loader; names the SONAME and its apk |
| license | the same model, `--deny 'GPL-3.0*'` | FAIL on license policy only; flags `libiconv`, loaded from the target image |
| transformer | INT8 transformer, int64 token ids | PASS |

`make demo` exits 0 only if all five give the expected verdict for the expected reason. The models are in [`models/`](models/), with random weights; their generators are in [`qverify/models/`](qverify/models/).

## Checking your own model

```bash
# inputs drawn from the model's signature; reports go to qverify-out/<model name>/
qverify check --model M.onnx --random-inputs 0 --require-quantized --deny 'GPL-3.0*'

# your own input tensors, a token-id model, and an explicit output folder
qverify check --model M.onnx --inputs my-inputs/ --out out/m
qverify check --model M.onnx --random-inputs 0 --int-high 30000 --out out/m
```

Other options: `--opt all|disable` (graph optimization level on both sides), `--deny-unknown`, `--ip GUEST`, `--verbose`. In CI, the exit code is the gate:

```bash
qverify check --model "$MODEL" --random-inputs 0 --require-quantized --out "out/$CI_JOB_ID" || exit 1
```

- `--random-inputs SEED` draws inputs from the model's signature (floats from N(0,1), integers from `[0, --int-high)`). `--inputs DIR` takes your own tensors instead; [`qverify/tensorspec.py`](qverify/tensorspec.py) defines the format.
- Supported tensor types: `f32`, `i64`, `i32`, `u8`, `bool`.
- Without `--ip`, each check cold-boots its own guest on a locked slot and stops it afterwards. With `--ip`, it uses a guest you booted and leaves it running.
- A model that keeps weights in external data files is rejected before boot; save it as a single file.
- `probe`, `bundle`, `run` and `verify` are also available as separate subcommands.

## What a PASS establishes

qverify is a CI check on a pinned setup: **one target image, one input set, one run**. A PASS says that on this image, with these inputs, the process loaded exactly the libraries listed, produced the host's outputs, and executed integer kernels. It does not measure accuracy, timing or memory, and it is not a safety argument. The loader trace is not authenticated. License results come from apk metadata at package granularity. With control flow in the graph, the quantized-execution count is approximate and the report says so. [docs/DESIGN.md](docs/DESIGN.md) lists every limit.

## Where QNX is in this repository

| What | Where |
| --- | --- |
| On-target program, cross-built with `qcc -Vgcc_ntox86_64` against QNX's onnxruntime package | [`qverify/runner/qv_run.c`](qverify/runner/qv_run.c), [`Makefile`](Makefile) (`make qverify`) |
| QNX runtime linker diagnostics: `DL_DEBUG=libs`, `ldd:FATAL` parsing, `/proc/boot` and `/system/lib` search order | `run_bundle()`, `parse_loader()`, `verify()` and `LIB_DIRS` in [`qverify/qverify.py`](qverify/qverify.py) |
| QNX package ecosystem: `repo.oss.qnx.com` APKINDEX, the SONAME-to-package closure, on-target `apk info -W` | [`qverify/setup_store.py`](qverify/setup_store.py), `load_store()` and `run_bundle()` in `qverify.py` |
| QNX Quick Start image lifecycle under QEMU: serial-console provisioning, `sshd` drop-in, cold boots with `-snapshot` | [`qverify/qnxvm.py`](qverify/qnxvm.py) |
| Acceptance run on a QNX 8.0 guest | [`qverify/demo.py`](qverify/demo.py) (`make demo`) |
| QNX-native smoke check: `ChannelCreate`, `TimerTimeout`, `MsgReceive` | [`starter/qnx_smoke.c`](starter/qnx_smoke.c) (`make qnx`) |
| Codelab for QNX 8.0; its x86-64 steps were run on clean guests | [`codelab/onnxruntime-c-qnx/`](codelab/onnxruntime-c-qnx/) |

## Codelab

[**Run ONNX Runtime models on QNX 8.0 from C, with INT8**](codelab/onnxruntime-c-qnx/onnxruntime-c-qnx.md) teaches the manual version of what qverify automates: cross-compiling against onnxruntime's C API with `qcc`, installing the package with `apk` (online or offline, with a pinned list), reading `DL_DEBUG=libs` when a binary won't start, comparing outputs with the host, proving from the profile that INT8 kernels ran, and mapping loaded libraries to packages and licenses. It is written in the `qnx/codelabs` Markdown format.

## Repository layout

```
qverify/qverify.py        check / probe / bundle / run / verify
qverify/runner/qv_run.c   on-target runner (onnxruntime C API, kernel profiling, optimization level)
qverify/reference.py      host reference with the target's onnxruntime version
qverify/setup_store.py    builds the local apk store from repo.oss.qnx.com (sha256-pinned)
qverify/qnxvm.py          QNX guest lifecycle under QEMU
qverify/demo.py           acceptance demo (make demo)
bin/qverify               launcher for qverify/qverify.py
qverify/htmlreport.py     report.html
qverify/tests/            host-side unit tests on synthetic fixtures
qverify/models/           generators for the models in models/
codelab/onnxruntime-c-qnx/  the codelab and its sources
devenv/                   dev container: Ubuntu 24.04, QEMU 10, guest networking
starter/                  QNX-native environment smoke check
docs/                     design notes, a sample report and the AI-use disclosure
```

## AI use

This project was built by one person working with AI coding assistants. [docs/AI_USE.md](docs/AI_USE.md) says which tools did what, and how their output was checked.

## License

Apache-2.0: see [LICENSE](LICENSE). qverify redistributes no QNX software and no third-party binaries; it downloads QNX's public apk packages at setup time. See [THIRD_PARTY.md](THIRD_PARTY.md). QNX is a trademark of BlackBerry Limited; this project is not affiliated with or endorsed by BlackBerry.
