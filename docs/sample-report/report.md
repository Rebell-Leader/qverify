# qverify report: `tiny_cnn_int8.onnx`

**Verdict: FAIL** on `QNX qnxqemu 8.0.0 2026/06/05-16:26:03EDT x86pc x86_64` (graph optimizations: `disable`)

| Check | Result | Detail |
| --- | --- | --- |
| loader | PASS | all libraries resolved |
| run | PASS | rc 0 |
| provenance | PASS | 98 loaded: 86 bundled, 12 from the image; 0 without a digest; 0 unexpected |
| parity | PASS | max abs diff 0 (atol 1e-05, rtol 0.0001) |
| quantized execution | FAIL | no integer kernels executed: the quantized model ran as float math (`Conv` ×2, `Gemm` ×1) |
| license policy | PASS | 0 flagged of 90 packages; 4 image libraries unidentified |
| runtime version | PASS | host reference 1.24.4, target 1.24.4 |

## Fix hints (failing checks)

- The quantized model ran as float math. Check that graph optimizations are enabled (`ORT_ENABLE_ALL`/`EXTENDED`) and that the QDQ pattern is supported on the CPU provider.

## Advisories (not failing)

- The image's `libc++.so.1`, `libc++abi.so.1` belong to `libc++-22.1.8_p0-r0` (target apk database); the onnxruntime apk set ships `libc++-22.1.8_p0-r1`. onnxruntime runs against the image's copy. Confirm this pairing is one you have tested, or install the matching package on the image.
- The image's `libunwind.so.1` belongs to `libunwind-22.1.8_p0-r0` (target apk database); the onnxruntime apk set ships `libunwind-22.1.8_p0-r1`. onnxruntime runs against the image's copy. Confirm this pairing is one you have tested, or install the matching package on the image.
- 4 image libraries have no apk match (libc.so.6, libgcc_s.so.1, libm.so.3, libregex.so.1); they are listed, not license-checked.

## Image libraries the model's process loads

Attribution: the target's own apk database (`apk info -W`) where it knows the file; otherwise byte equality with the one candidate file in the local apk store.

| SONAME | Path | Attribution |
| --- | --- | --- |
| `libc++.so.1` | `/usr/lib/libc++.so.1.0` | libc++-22.1.8_p0-r0 |
| `libc++abi.so.1` | `/usr/lib/libc++abi.so.1.0` | libc++-22.1.8_p0-r0 |
| `libc.so.6` | `/proc/boot/libc.so.6` | not apk-managed; no store candidate |
| `libcatalog.so.1` | `/usr/lib/libcatalog.so.1` | qnx-microkernel-8.0.5-r1 |
| `libgcc_s.so.1` | `/proc/boot/libgcc_s.so.1` | not apk-managed; no store candidate |
| `libiconv.so.2` | `/usr/lib/libiconv.so.2.7.0` | libiconv-1.18-r0 |
| `libicudata.so.76` | `/usr/lib/libicudata.so.76` | icu-libs-76.1-r7 |
| `libicuuc.so.76` | `/usr/lib/libicuuc.so.76` | icu-libs-76.1-r7 |
| `libm.so.3` | `/proc/boot/libm.so.3` | not apk-managed; no store candidate |
| `libregex.so.1` | `/proc/boot/libregex.so.1` | not apk-managed; no store candidate |
| `libunwind.so.1` | `/usr/lib/libunwind.so.1.0` | libunwind-22.1.8_p0-r0 |
| `libz.so.1` | `/usr/lib/libz.so.1.3.1.zlib-ng` | zlib-ng-2.2.5-r0 |

## Executed compute kernels (from the onnxruntime profile)

Integer: none

Float: `Conv` ×2, `Gemm` ×1

## Licenses (deny: nothing)

| License (apk metadata) | Packages | Examples |
| --- | --- | --- |
| Apache-2.0 | 82 | `abseil-cpp-base-20250814.1-r0`, `abseil-cpp-city-20250814.1-r0`, `abseil-cpp-civil-time-20250814.1-r0`, … (+79) |
| BSD-3-Clause | 3 | `libprotobuf-31.1-r1`, `libutf8-range-31.1-r1`, `re2-2025.11.05-r0` |
| GPL-3.0-only LGPL-2.1-only | 1 | `libiconv-1.18-r0` |
| ICU | 1 | `icu-libs-76.1-r7` |
| MIT | 1 | `onnxruntime-1.24.4-r0` |
| UNKNOWN | 1 | `qnx-microkernel-8.0.5-r1` |
| Zlib | 1 | `zlib-ng-2.2.5-r0` |

<details><summary>Every package</summary>

| Package | License | Source |
| --- | --- | --- |
| `abseil-cpp-base-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-city-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-civil-time-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-cord-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-cord-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-cordz-functions-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-cordz-handle-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-cordz-info-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-crc-cord-state-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-crc-cpu-detect-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-crc-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-crc32c-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-debugging-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-decode-rust-punycode-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-demangle-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-demangle-rust-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-die-if-null-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-examine-stack-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-exponential-biased-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-commandlineflag-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-commandlineflag-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-config-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-marshalling-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-private-handle-accessor-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-program-name-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-flags-reflection-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-graphcycles-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-hash-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-hashtablez-sampler-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-int128-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-kernel-timeout-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-leak-check-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-entry-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-globals-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-initialize-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-check-op-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-conditions-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-fnmatch-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-format-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-globals-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-log-sink-set-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-message-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-nullguard-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-proto-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-internal-structured-proto-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-severity-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-log-sink-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-malloc-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-distributions-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-entropy-pool-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-platform-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-randen-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-randen-hwaes-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-randen-hwaes-impl-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-randen-slow-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-internal-seed-material-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-seed-gen-exception-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-random-seed-sequences-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-raw-hash-set-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-raw-logging-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-spinlock-wait-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-stacktrace-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-status-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-statusor-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-str-format-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-strerror-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-string-view-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-strings-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-strings-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-symbolize-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-synchronization-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-throw-delegate-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-time-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-time-zone-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-tracing-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-utf8-for-code-point-20250814.1-r0` | Apache-2.0 | bundle |
| `abseil-cpp-vlog-config-internal-20250814.1-r0` | Apache-2.0 | bundle |
| `flatbuffers-25.12.19-r0` | Apache-2.0 | bundle |
| `libprotobuf-31.1-r1` | BSD-3-Clause | bundle |
| `libutf8-range-31.1-r1` | BSD-3-Clause | bundle |
| `onnx-1.20.1-r0` | Apache-2.0 | bundle |
| `onnxruntime-1.24.4-r0` | MIT | bundle |
| `re2-2025.11.05-r0` | BSD-3-Clause | bundle |
| `libc++-22.1.8_p0-r0` | Apache-2.0 | image (target apk database) |
| `qnx-microkernel-8.0.5-r1` | UNKNOWN | image (target apk database) |
| `libiconv-1.18-r0` | GPL-3.0-only LGPL-2.1-only | image (target apk database) |
| `icu-libs-76.1-r7` | ICU | image (target apk database) |
| `libunwind-22.1.8_p0-r0` | Apache-2.0 | image (target apk database) |
| `zlib-ng-2.2.5-r0` | Zlib | image (target apk database) |

</details>

Footprint: 86 bundled libraries from 84 apks (27.7 MB); 98 libraries loaded in total.
