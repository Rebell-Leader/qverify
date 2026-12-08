QCC ?= qcc
CFLAGS ?= -O2 -g
WARNINGS := -Wall -Wextra -Wpedantic
SMOKE_SOURCE := starter/qnx_smoke.c

.DELETE_ON_ERROR:
.PHONY: help host test qnx qnx-x86_64 qnx-aarch64 qverify qverify-test setup demo

help:
	@printf '%s\n' \
		'make setup        Fetch QNX'"'"'s onnxruntime apks and their library closure (pinned sha256)' \
		'make qverify      Cross-build the qverify target programs with qcc' \
		'make qverify-test Run the qverify unit tests (host only, no target)' \
		'make demo         Acceptance demo: five checks on a cold-booted QNX 8.0 guest' \
		'make test         Build and run the Linux host smoke check' \
		'make qnx          Cross-build the smoke check for QNX x86-64 (QEMU)' \
		'make qnx-aarch64  Cross-build the smoke check for QNX AArch64 (e.g. Pi 5)'

host: build/host/qnx-smoke

test: host
	./build/host/qnx-smoke

qnx: qnx-x86_64

qnx-x86_64: build/qnx-x86_64/qnx-smoke

qnx-aarch64: build/qnx-aarch64/qnx-smoke

build/host/qnx-smoke: $(SMOKE_SOURCE) Makefile
	@mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) -D_POSIX_C_SOURCE=200809L $(CFLAGS) $(WARNINGS) -std=c11 $(LDFLAGS) -o "$@" "$<" $(LDLIBS)

build/qnx-x86_64/qnx-smoke: QNX_VARIANT := gcc_ntox86_64
build/qnx-aarch64/qnx-smoke: QNX_VARIANT := gcc_ntoaarch64le

build/qnx-x86_64/qnx-smoke build/qnx-aarch64/qnx-smoke: $(SMOKE_SOURCE) Makefile
	@command -v "$(QCC)" >/dev/null || { printf '%s\n' 'qcc is unavailable. Source qnxsdp-env.sh from a licensed QNX SDP 8.0 install. See README.md.' >&2; exit 1; }
	@mkdir -p "$(@D)"
	"$(QCC)" -V$(QNX_VARIANT) $(CPPFLAGS) -D_QNX_SOURCE -DREQUIRE_QNX $(CFLAGS) $(WARNINGS) -std=c11 $(LDFLAGS) -o "$@" "$<" $(LDLIBS)

# ---- qverify (README.md). Run inside the dev container with qnxsdp-env.sh sourced.
APK_ROOT ?= $(HOME)/qnx-apk
ORT_ROOT ?= $(APK_ROOT)/8.0.5-x86_64/extract
# Python with numpy, onnx and onnxruntime==1.24.4 (requirements.txt)
QV_PY ?= $(if $(wildcard $(HOME)/qv-venv/bin/python),$(HOME)/qv-venv/bin/python,python3)
QV_CFLAGS := -Vgcc_ntox86_64 -std=gnu11 -O2 -Wall -Wextra
QV_ORT := -I$(ORT_ROOT)/ort-dev/usr/include/onnxruntime -L$(ORT_ROOT)/ort/usr/lib -l:libonnxruntime.so.1 -Wl,--allow-shlib-undefined

qverify: build/qverify/qv_run

build/qverify/qv_run: qverify/runner/qv_run.c
	@command -v "$(QCC)" >/dev/null || { printf '%s\n' 'qcc is unavailable. Source qnxsdp-env.sh from a QNX SDP 8.0 install.' >&2; exit 1; }
	@test -d "$(ORT_ROOT)/ort-dev" || { printf '%s\n' 'onnxruntime headers are missing: run "make setup" first.' >&2; exit 1; }
	@mkdir -p "$(@D)"
	"$(QCC)" $(QV_CFLAGS) "$<" $(QV_ORT) -o "$@"

qverify-test:
	$(QV_PY) -m unittest discover -s qverify/tests

setup:
	$(QV_PY) qverify/setup_store.py --apk-root "$(APK_ROOT)"

demo: build/qverify/qv_run
	QVERIFY_APK_ROOT="$(APK_ROOT)" $(QV_PY) qverify/demo.py --out build/demo $(DEMO_FLAGS)
