# qverify design notes

This page explains how each check works, what a verdict rests on, and where the limits are. The [README](../README.md) has the overview and the quick start.

## Why on the target

Three of the four questions qverify answers depend on the target image, not on the model:

- **Which libraries load** depends on what the image already ships and on the loader's search order. On the QNX Quick Start image some of onnxruntime's dependencies come from the image and the rest have to be supplied.
- **Which kernels run** depends on the onnxruntime build and its session options on that target.
- **What is missing** is only known once the QNX runtime linker has tried.

So qverify runs the real model in a real process on a clean guest and reads what the system itself reports. The host only prepares inputs, computes the reference, and judges.

## The pipeline

| Step | Where | What happens |
| --- | --- | --- |
| inputs | host | `--random-inputs SEED` draws tensors from the model's signature, or `--inputs DIR` supplies them. |
| reference | host | [`reference.py`](../qverify/reference.py) runs the model with a host onnxruntime of the target's version, with the same optimization level and one thread. |
| probe | guest | Lists every library the image ships in the loader's configured search path (`getconf _CS_LIBPATH`: `/proc/boot`, `/system/lib` and `/system/lib/dll` on the Quick Start image), then in `/usr/lib` and `/lib`. |
| bundle | host | Computes the DT_NEEDED closure of `qv_run` and `libonnxruntime` with `readelf`. A SONAME the image has comes from the image, and the walk stops there, because the image's files aren't on the host; anything else comes from QNX's extracted apks. Writes a manifest with a sha256, package, version, repository URL and license per library. Whatever cannot be satisfied is recorded before the model runs (preflight), so a missing package is named even if the target's own log is unhelpful. |
| run | guest | Unpacks the bundle into a fresh, uniquely named directory and runs `qv_run` under `DL_DEBUG=libs` with onnxruntime's kernel profiling on. Then hashes every library the process loaded with `openssl dgst -sha256`, bundled or not, and asks `apk info -W` which installed package owns each image library. |
| verify | host | Judges the checks below and writes `verdict.json`, `report.md` and `report.html`. |

Each `check` without `--ip` cold-boots its own guest from a prepared base disk with QEMU's `-snapshot`, so no state survives from one check to the next. Guest slots are locked, so concurrent checks never share a VM.

## The checks

**loader.** A library counts as missing only if the loader reports it as fatal (`ldd:FATAL: Could not load library …`), or if it failed to open with ENOENT, was never found later, and the process died before the runner could report anything. Search-path misses for a library that the loader then finds elsewhere are normal and are not reported. Unresolved symbols and permission errors fail this check too. The fix hint names the apk that supplies the SONAME.

**run.** The runner's exit status. onnxruntime errors (`QV_ERROR:` lines) and deaths by signal belong here, so a model that fails to load is never misreported as a missing library.

**provenance.** Every loaded library must be accounted for:

- A library loaded from the bundle directory must be the manifest's file for that SONAME, and its sha256 computed *on the guest* must equal the manifest's.
- A library loaded from anywhere else must sit at an exact path the probe recorded.
- A SONAME loaded from two places fails. A closure library that never appears in the loader trace fails, because DT_NEEDED libraries load at process start. A library without a digest fails.

Image libraries are then attributed. The target's own apk database is preferred. Without an owner, byte equality with the one candidate file in the local store counts. A library with neither is listed as "not apk-managed": on the Quick Start image those are the boot-image libraries under `/proc/boot`.

**parity.** Integer and bool outputs must equal the host's exactly. Float outputs must satisfy `|Δ| ≤ 1e-5 + 1e-4·|host|`, with matching NaN and infinity positions. Shapes and types must match. On the same CPU architecture as the host we have seen identical bit patterns; across architectures onnxruntime picks different kernels, which is what the tolerance is for.

**quantized execution.** The model "declares quantization" if its graph (subgraphs included) contains QDQ ops or pre-fused integer ops such as `DynamicQuantizeMatMul`. For such a model the check needs:

1. a kernel profile from the run
2. at least one integer kernel (`QLinearConv`, `QGemm`, `MatMulInteger`, …) executed on the CPU provider
3. no more float compute kernels (`Conv`, `MatMul`, `Gemm` and their fused forms) than the graph has compute nodes that are *not* fed by `DequantizeLinear`

Kernels are counted per distinct executed node. Rule 3 is what catches a partial fallback: dynamic quantization legitimately leaves some MatMuls in float, and those are budgeted from the graph. When the model names its nodes there is a sharper rule as well: a QDQ-wrapped node that shows up in the profile as a float kernel under its own name fails the check, whatever the totals are. `--require-quantized` also fails a model that declares no quantization at all.

**license policy.** `--deny` takes glob patterns over SPDX license ids. Each package's declared expression is evaluated: `OR` needs one compliant side, `AND` needs all (the apk convention of space-separated ids is read as `AND`), and `X WITH exception` is treated as `X`. A malformed expression is flagged as unparseable when a policy is set. The policy covers bundled packages and image libraries that were attributed to a package. `--deny-unknown` also fails packages that declare no license.

**runtime version.** The onnxruntime version the target reports must equal the host reference's. This check is part of `check`; the standalone `verify` subcommand doesn't know the host's version.

## Exit codes and outputs

| Exit | Meaning |
| --- | --- |
| 0 | every check passed |
| 1 | at least one check failed; the report says which and suggests a fix |
| 2 | the check could not run (no guest, a failed copy, an unsupported tensor type); an `ERROR` verdict is written and old reports are removed first |

An infrastructure failure is never turned into a verdict about the model.

## Limits

- **Scope.** One image, one input set, one run. qverify does not measure accuracy, latency, memory or scheduling behaviour.
- **Trust.** Provenance rests on the loader's `DL_DEBUG=libs` trace and digests computed on the target. The trace is not authenticated, so this is a release check against mistakes, not a defence against a hostile image.
- **Attribution.** Byte equality with a store file identifies a package. Different bytes do not by themselves show a version or ABI mismatch, and the report words it that way.
- **Licenses.** Results come from apk metadata at package granularity. A package that declares two licenses for two components is flagged as a whole. Image libraries that no package owns are listed and not judged.
- **Quantized execution is partly a count.** onnxruntime renames nodes when it fuses them, and many exported models don't name their nodes at all, so executed kernels can't always be matched to graph nodes one to one. Where names don't match, the check compares totals. A fallback in one quantized node could then be masked if the optimizer removed a float node elsewhere. The report lists every executed integer and float kernel so this can be inspected.
- **Closure.** The closure is computed from the files on the host. Dependencies that image libraries pull in are covered by the trace-side rule (every load must be at a probed image path) and are attributed afterwards, but they aren't predicted in advance.
- **Control flow.** With `If`, `Loop` or `Scan`, untaken branches count toward the float budget, so the quantized-execution result is approximate and the report says so.
- **Tensors.** `f32`, `i64`, `i32`, `u8` and `bool` inputs and outputs.
- **Targets.** Developed and tested on the x86-64 Quick Start image under QEMU. The loader, apk and bundle logic is architecture-neutral, but the store setup and the pinned package list are x86-64 only, and nothing was run on aarch64 hardware.
- **Runtime.** QNX's onnxruntime 1.24.4-r0 package and its CPU execution provider.

## How it was validated

- **Acceptance demo** ([`qverify/demo.py`](../qverify/demo.py), `make demo`): five cases through the public CLI on a cold-booted guest. Three must fail, each on one named check, and the script verifies the reason and the exit code, not just the verdict.
- **Unit tests** ([`qverify/tests/`](../qverify/tests/), `make qverify-test`): host-side logic on synthetic fixtures, including loader-log parsing, the SPDX evaluator, closure resolution, symlink confinement for untrusted apks, the exit-code matrix and teardown after a failed boot.
- **Pre-registered acceptance criteria.** Before any qverify code existed, the pass/fail criteria for the idea were written down: bit-level parity with full library accounting, a missing-library diagnosis that names the package, detection of silent de-quantization, and a license flag with complete license reporting. That test ran on two cold boots with a trained model that can't be redistributed. The demo is its public form: the same four criteria on redistributable models. It is narrower in one way, since it uses one cold boot per run; run `make demo` twice for two.
- **Independent review.** Each development stage was reviewed blind by two other AI systems. Their findings drove most of the hardening listed above (see [AI_USE.md](AI_USE.md)).
