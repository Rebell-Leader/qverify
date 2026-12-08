#!/usr/bin/env python3
"""qverify: an on-target release check for ONNX models deployed to QNX 8.0.

It answers the questions a successful inference smoke test does not:
  * Which libraries does the model's process actually load on this target image, from
    where, from which QNX apk, under which license?            (bundle + provenance)
  * Do the target's outputs match a same-version host reference?  (parity)
  * Did the quantized kernels actually execute, or did the model
    silently run de-quantized float math?                        (quantized execution)
  * If the process cannot start, which SONAME is missing and which apk supplies it?

Runs on the development host (the dev container) with numpy, onnx and an onnxruntime of
the target's version. Subcommands:
  check     everything below in one step, with a report and a CI exit code (0/1/2)
  probe     boot the target image once and record its own shared libraries
  bundle    stage runner + model + inputs + the minimal library closure, with a manifest
  run       copy a bundle to a booted guest, run it under the loader's debug log, fetch results
  verify    judge a run against a host reference; writes verdict.json
See qverify/demo.py for the acceptance demo and docs/DESIGN.md for what a PASS establishes.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import textwrap
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qnxvm  # noqa: E402
from htmlreport import render_html  # noqa: E402
from tensorspec import read_spec, write_spec  # noqa: E402,F401

# The local package store built by setup_store.py (override with QVERIFY_APK_ROOT)
APK_ROOT = Path(os.environ.get("QVERIFY_APK_ROOT") or Path.home() / "qnx-apk")
LIB_DIRS = ["/proc/boot", "/system/lib", "/system/lib/dll", "/usr/lib", "/lib"]
QUANT_DECL = None  # set below: QDQ/dynamic-quant ops plus every pre-fused integer kernel
INT_KERNELS = {"QLinearConv", "QLinearMatMul", "QGemm", "MatMulInteger", "ConvInteger", "MatMulIntegerToFloat",
               "DynamicQuantizeMatMul", "QLinearAdd", "QLinearMul", "QLinearGlobalAveragePool",
               "QLinearAveragePool", "QLinearSigmoid", "QLinearLeakyRelu", "QLinearConcat", "QLinearSoftmax",
               "QLinearWhere", "QAttention", "NhwcQLinearConv"}
QUANT_DECL = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"} | INT_KERNELS
FLOAT_HEAVY = {"Conv", "FusedConv", "NchwcConv", "MatMul", "Gemm", "FusedGemm", "FusedMatMul"}
ATOL, RTOL = 1e-5, 1e-4


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def needed(path):
    out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True).stdout
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)


def ssh(ip, cmd, timeout=600):
    return qnxvm.ssh(ip, cmd, timeout=timeout)


def ssh_ok(ip, cmd, timeout=600):
    """ssh that must succeed: an infrastructure failure is an error (exit 2), never a verdict."""
    r = qnxvm.ssh(ip, cmd, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"guest command failed (rc {r.returncode}): {cmd[:120]}: {r.stderr.strip()[-300:]}")
    return r


def scp(src, dst, timeout=600):
    subprocess.run(["scp", "-q", *qnxvm.SSH_OPTS, src, dst], check=True, timeout=timeout)


# ---------------------------------------------------------------- package store (QNX apks)

SONAME_PACKAGE = {
    "libprotobuf": "libprotobuf", "libprotobuf-lite": "libprotobuf-lite",
    "libutf8_range": "libutf8-range", "libutf8_validity": "libutf8-range",
    "libonnx": "onnx", "libonnx_proto": "onnx", "libre2": "re2", "libflatbuffers": "flatbuffers",
    "libicuuc": "icu-libs", "libicui18n": "icu-libs", "libicudata": "icu-data",
    "libiconv": "libiconv", "libcharset": "libiconv", "libc++": "libc++", "libc++abi": "libc++",
    "libunwind": "libunwind", "libz": "zlib-ng", "libonnxruntime": "onnxruntime",
    "libonnxruntime_providers_shared": "onnxruntime",
}


def pkg_name(name_version):
    """'libc++-22.1.8_p0-r1' -> 'libc++' (apk versions start at the last '-<digit>' before '-r<n>')."""
    m = re.match(r"(.+?)-\d[^-]*-r\d+$", name_version)
    return m.group(1) if m else name_version


def package_for(soname):
    base = soname.split(".so")[0]
    if base.startswith("libabsl_"):
        return "abseil-cpp-" + base[len("libabsl_"):].replace("_", "-")
    return SONAME_PACKAGE.get(base)


def load_store(store_dirs, index_root):
    """Map every library file in the extracted apks to its package record."""
    meta = {}
    for idx in Path(index_root).glob("*/APKINDEX.tar.gz"):
        with tarfile.open(idx) as t:
            text = t.extractfile("APKINDEX").read().decode()
        repo = idx.parent.name.replace("-", "/", 1)
        for blk in text.strip().split("\n\n"):
            d = dict((l[0], l[2:]) for l in blk.splitlines() if len(l) > 2 and l[1] == ":")
            if "P" in d:
                meta[f'{d["P"]}-{d["V"]}'] = {"name": d["P"], "version": d["V"], "license": d.get("L", ""),
                                              "upstream": d.get("U", ""), "repo": repo,
                                              "url": f"https://repo.oss.qnx.com/{repo}/x86_64/{d['P']}-{d['V']}.apk"}
    libs = {}
    for sd in store_dirs:
        for pkgdir in sorted(Path(sd).iterdir()):
            key = pkgdir.name
            rec = meta.get(key, {"name": key, "version": "", "license": "UNKNOWN", "repo": "", "url": ""})
            for lib in (pkgdir / "usr/lib").glob("*.so*") if (pkgdir / "usr/lib").is_dir() else []:
                real = real_in_package(lib, pkgdir)
                if real:  # one version per SONAME: the store holds one extracted version of each package
                    libs.setdefault(lib.name, (real, rec))
    return libs, meta


def load_apk_meta(index_root):
    """name-version -> {license, repo} for every package in the cached APKINDEX files."""
    meta = {}
    for idx in Path(index_root).glob("*/APKINDEX.tar.gz"):
        with tarfile.open(idx) as t:
            text = t.extractfile("APKINDEX").read().decode()
        for blk in text.strip().split("\n\n"):
            d = dict((l[0], l[2:]) for l in blk.splitlines() if len(l) > 2 and l[1] == ":")
            if "P" in d:
                meta.setdefault(f'{d["P"]}-{d["V"]}', {"license": d.get("L", ""),
                                                       "repo": idx.parent.name.replace("-", "/", 1)})
    return meta


def real_in_package(p, root):
    """Follow symlinks inside an extracted (untrusted) apk. An absolute link target is taken
    relative to the package root, never the host's /; anything that escapes the package or
    dangles is ignored."""
    root = root.resolve()
    for _ in range(16):
        if not p.is_symlink():
            r = p.resolve()
            return r if r.is_file() and r.is_relative_to(root) else None
        t = os.readlink(p)
        p = root / t.lstrip("/") if os.path.isabs(t) else p.parent / t
    return None


# ---------------------------------------------------------------- probe

def cmd_probe(a):
    qnxvm.start(a.slot, qnxvm.BASE, snapshot=True)
    try:
        ip, _ = qnxvm.wait_ssh(a.slot)
        image = probe_image(ip)
    finally:
        qnxvm.stop(a.slot)
    Path(a.out).write_text(json.dumps(image, indent=2) + "\n")
    print(f"{len(image['libs'])} libraries on image '{image['uname']}' -> {a.out}")


def probe_image(ip):
    uname = ssh_ok(ip, "uname -a").stdout.strip()
    # The loader's configured search path comes first, in its own order, then the usual directories.
    conf = [d for d in ssh(ip, "getconf _CS_LIBPATH").stdout.strip().split(":") if re.fullmatch(r"/[\w./+-]*", d)]
    dirs = conf + [d for d in LIB_DIRS if d not in conf]
    r = ssh(ip, " ; ".join(f"ls -1 {d} 2>/dev/null | sed 's|^|{d}/|'" for d in dirs))
    libs, paths = {}, []
    for p in r.stdout.split():
        name = p.rsplit("/", 1)[-1]
        if ".so" in name:
            libs.setdefault(name, p)  # first hit in loader search order wins
            paths.append(p)
    return {"uname": uname, "lib_dirs": dirs, "libs": libs, "paths": sorted(set(paths))}


# ---------------------------------------------------------------- bundle

def resolve_closure(roots, image_libs, store_libs):
    """DT_NEEDED closure. Returns (bundle {soname: (path, rec)}, from_image {soname: path}, missing [soname])."""
    bundle, from_image, missing, queue, seen = {}, {}, [], [], set()
    for r in roots:
        queue.extend(needed(r))
    while queue:
        so = queue.pop()
        if so in seen:
            continue
        seen.add(so)
        if so in store_libs and so not in image_libs:
            path, rec = store_libs[so]
            bundle[so] = (path, rec)
            queue.extend(needed(path.resolve()))
        elif so in image_libs:
            from_image[so] = image_libs[so]
        elif so in store_libs:
            path, rec = store_libs[so]
            bundle[so] = (path, rec)
            queue.extend(needed(path.resolve()))
        else:
            missing.append(so)
    return bundle, from_image, missing


def spdx_compliant(expr, deny):
    """Evaluate a license expression: (compliant?, denied ids seen). OR needs one compliant
    side, AND (or the apk convention of space-separated ids) needs all. 'X WITH exc' is X."""
    toks = [t.upper() if t.upper() in {"AND", "OR", "WITH"} else t for t in re.findall(r"\(|\)|[^\s()]+", expr)]
    ops = {"AND", "OR", "WITH", "(", ")"}
    pos, bad = 0, False

    def factor():
        nonlocal pos, bad
        if pos < len(toks) and toks[pos] == "(":
            pos += 1
            r = disj()
            if pos < len(toks) and toks[pos] == ")":
                pos += 1
            else:
                bad = True
            return r
        tok = toks[pos] if pos < len(toks) else ""
        if not tok or tok in ops:
            bad = True
        pos += 1
        if pos < len(toks) and toks[pos] == "WITH":
            if pos + 1 >= len(toks) or toks[pos + 1] in ops:
                bad = True
            pos += 2
        hit = {tok} if any(fnmatch.fnmatch(tok.lower(), pat.lower()) for pat in deny) else set()
        return not hit, hit

    def conj():
        nonlocal pos
        ok, hits = factor()
        while pos < len(toks) and toks[pos] not in {"OR", ")"}:
            pos += 1 if toks[pos] == "AND" else 0
            o, h = factor()
            ok, hits = ok and o, hits | h
        return ok, hits

    def disj():
        nonlocal pos
        ok, hits = conj()
        while pos < len(toks) and toks[pos] == "OR":
            pos += 1
            o, h = conj()
            ok, hits = ok or o, hits | h
        return ok, (set() if ok else hits)

    ok, hits = disj()
    return ok, hits, bad or pos < len(toks)


def license_flags(packages, deny, deny_unknown=False):
    """packages: [{"package", "license"}] -> the ones whose license expression cannot be
    satisfied without a denied license id (see spdx_compliant)."""
    flags = []
    for p in packages:
        lic = (p.get("license") or "").strip()
        if not lic or lic.upper() in {"UNKNOWN", "NOASSERTION"}:
            if deny_unknown:
                flags.append({"package": p["package"], "license": lic or "(none)", "matched": ["unknown"]})
            continue
        ok, hits, malformed = spdx_compliant(lic, deny)
        if malformed and (deny or deny_unknown):
            flags.append({"package": p["package"], "license": lic, "matched": ["unparseable expression"]})
        elif not ok:
            flags.append({"package": p["package"], "license": lic, "matched": sorted(hits)})
    return flags


def make_bundle(model, inputs, runner, image, store, index, out, omit=None, deny=None, extra_bins=None,
                deny_unknown=False):
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "bin").mkdir(parents=True)
    (out / "lib").mkdir()
    store_libs, _ = load_store(store, index)
    runner = Path(runner)
    shutil.copy2(runner, out / "bin" / "qv_run")
    extras = [Path(b) for b in extra_bins or []]
    for b in extras:  # additional target programs to stage next to the runner
        shutil.copy2(b, out / "bin" / b.name)
    shutil.copy2(model, out / "model.onnx")
    shutil.copytree(inputs, out / "in")

    bundle, from_image, missing = resolve_closure([runner, *extras], image["libs"], store_libs)
    omitted = []
    for so in omit or []:
        if so in bundle:
            omitted.append({"soname": so, "package": f'{bundle[so][1]["name"]}-{bundle[so][1]["version"]}'})
            del bundle[so]
    for so, (path, rec) in sorted(bundle.items()):
        real = path.resolve()
        dst = out / "lib" / real.name
        if not dst.exists():
            shutil.copy2(real, dst)
        if real.name != so:
            (out / "lib" / so).symlink_to(real.name)
    packages = {}
    for so, (path, rec) in bundle.items():
        packages.setdefault(f'{rec["name"]}-{rec["version"]}', rec)
    libs = [{"soname": so, "file": path.resolve().name, "sha256": sha256(path.resolve()),
             "package": f'{rec["name"]}-{rec["version"]}'} for so, (path, rec) in sorted(bundle.items())]
    preflight = []  # what the bundle cannot satisfy, found before any boot
    for so in missing + [o["soname"] for o in omitted]:
        pkg = package_for(so)
        preflight.append({"soname": so, "supplied_by": next((f'{r["name"]}-{r["version"]}' for l, (p, r) in
                                                              store_libs.items() if l == so), pkg)})
    # Libraries the image provides: remember what the store would have supplied, so the run can
    # attribute the image's copy to an apk by content (and flag skew when the bytes differ).
    store_index = {so: {"package": f'{rec["name"]}-{rec["version"]}', "license": rec["license"],
                        "sha256": sha256(path)} for so, (path, rec) in store_libs.items()}
    image_candidates = {}
    for so in from_image:
        if so in store_libs:
            path, rec = store_libs[so]
            image_candidates[so] = {"package": f'{rec["name"]}-{rec["version"]}', "license": rec["license"],
                                    "store_sha256": sha256(path.resolve())}
    manifest = {
        "image_candidates": image_candidates, "store_index": store_index, "apk_index": str(index),
        "image": image["uname"], "model": {"file": Path(model).name, "sha256": sha256(model)},
        "runner": {"sha256": sha256(runner)}, "libs": libs, "from_image": from_image,
        "packages": sorted(packages.values(), key=lambda r: r["name"]),
        "omitted": omitted, "preflight_missing": preflight,
        "license_policy": {"deny": deny or [], "deny_unknown": deny_unknown, "flags": license_flags(
            [{"package": f'{r["name"]}-{r["version"]}', "license": r["license"]} for r in packages.values()],
            deny or [], deny_unknown)},
        "bytes": sum((out / "lib" / l["file"]).stat().st_size for l in libs),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def cmd_bundle(a):
    m = make_bundle(a.model, a.inputs, a.runner, json.loads(Path(a.image).read_text()), a.store, a.index, a.out,
                    a.omit, a.deny, deny_unknown=a.deny_unknown)
    print(json.dumps({"bundle": a.out, "libs": len(m["libs"]), "packages": len(m["packages"]),
                      "from_image": len(m["from_image"]), "bytes": m["bytes"], "preflight_missing": m["preflight_missing"],
                      "license_flags": m["license_policy"]["flags"]}))


# ---------------------------------------------------------------- run on target

def run_bundle(bundle, ip, case, opt):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", case) or ".." in case:
        raise ValueError(f"case name {case!r}: start with a letter, digit or '_'; use only [A-Za-z0-9_.-]; no '..'")
    bundle = Path(bundle)
    tgz = bundle.parent / f"{bundle.name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(bundle, arcname=case)
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", case) or ".." in case:
        raise ValueError(f"case name {case!r}: start with a letter, digit or '_'; use only [A-Za-z0-9_.-]; no '..'")
    gdir = f"/tmp/qv/{case}"
    q = shlex.quote
    ssh_ok(ip, f"rm -rf {q(gdir)} && mkdir -p /tmp/qv")
    scp(str(tgz), f"root@{ip}:/tmp/qv/{case}.tar.gz")
    ssh_ok(ip, f"cd /tmp/qv && tar xzf {q(case + '.tar.gz')} && mkdir -p {q(gdir)}/out")
    env = f"LD_LIBRARY_PATH={q(gdir + '/lib')}"
    run = ssh(ip, f"cd {gdir} && {env} DL_DEBUG=libs ./bin/qv_run --model model.onnx --in in --out out "
                  f"--opt {opt} --profile prof --threads 1 > run.stdout 2> loader.log; echo rc=$?")
    ldd = ssh(ip, f"cd {gdir} && {env} ldd ./bin/qv_run 2>&1")
    (bundle / "ldd.txt").write_text(ldd.stdout)
    realdir = ssh_ok(ip, f"cd {q(gdir)} && pwd -P").stdout.strip()  # e.g. /tmp is a symlink to /data/var/tmp
    log = ssh_ok(ip, f"cat {q(gdir)}/loader.log").stdout
    loaded_paths = sorted(set(re.findall(r"loaded from: (\S+)", log)))
    hashes = {}
    for i in range(0, len(loaded_paths), 40):  # every loaded library, bundled or from the image
        out = ssh_ok(ip, "openssl dgst -sha256 " + " ".join(q(x) for x in loaded_paths[i:i + 40])).stdout
        hashes.update({m.group(1): m.group(2) for m in re.finditer(r"SHA2?-?256\((\S+)\)=\s*([0-9a-f]{64})", out)})
    ssh_ok(ip, f"cd {q(gdir)} && tar czf {q('/tmp/qv/' + case + '-results.tgz')} run.stdout loader.log out "
               f"$(ls prof*.json 2>/dev/null)")
    res = bundle / "results"
    shutil.rmtree(res, ignore_errors=True)
    res.mkdir()
    scp(f"root@{ip}:/tmp/qv/{case}-results.tgz", str(res / "results.tgz"))
    with tarfile.open(res / "results.tgz") as t:
        t.extractall(res, filter="data")
    owners = {}
    image_side = [x for x in loaded_paths if not x.startswith((realdir + "/", gdir + "/"))]
    for i in range(0, len(image_side), 40):  # the target's own package database (apk), if it has one
        r = ssh(ip, "apk info -W " + " ".join(q(x) for x in image_side[i:i + 40]) + " 2>&1")
        owners.update({m.group(1): m.group(2) for m in re.finditer(r"(\S+) is owned by (\S+)", r.stdout)})
    m = re.search(r"rc=(\d+)", run.stdout)
    if not m:
        raise RuntimeError(f"no exit status from the target run: {run.stderr.strip()[-300:]}")
    rc = int(m.group(1))
    (res / "rc.txt").write_text(f"{rc}\n")
    (res / "guest.json").write_text(json.dumps({"staging_dir": gdir, "real_dir": realdir,
                                                "loaded_sha256": hashes, "apk_owners": owners}, indent=2) + "\n")
    return rc


def cmd_run(a):
    print(json.dumps({"rc": run_bundle(a.bundle, a.ip, a.case, a.opt)}))


# ---------------------------------------------------------------- verify

def model_quant_info(model):
    """Quantization the model declares (subgraphs included); how many float-heavy compute nodes
    are *not* fed by DequantizeLinear, i.e. are allowed to run as float kernels; whether the graph
    has control flow; and the names of the QDQ-wrapped compute nodes that have one."""
    import onnx
    m = onnx.load(str(model), load_external_data=False)
    ops, unwrapped, control_flow, wrapped_names = set(), 0, False, set()

    def walk(g):
        nonlocal unwrapped, control_flow
        producer = {o: n.op_type for n in g.node for o in n.output}
        for n in g.node:
            ops.add(n.op_type)
            control_flow |= n.op_type in {"If", "Loop", "Scan"}
            if n.op_type in FLOAT_HEAVY and not fed_by_dq(n.input[0] if n.input else "", g, producer):
                unwrapped += 1
            elif n.op_type in FLOAT_HEAVY and n.name:
                wrapped_names.add(n.name)
            for at in n.attribute:
                if at.type == onnx.AttributeProto.GRAPH:
                    walk(at.g)
                for sg in at.graphs:
                    walk(sg)
    walk(m.graph)
    return sorted(ops & QUANT_DECL), unwrapped, control_flow, wrapped_names


LAYOUT_OPS = {"Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Identity"}


def fed_by_dq(tensor, g, producer=None):
    """True if `tensor` comes from DequantizeLinear, possibly through layout-only ops."""
    by_out = {o: n for n in g.node for o in n.output}
    for _ in range(8):
        n = by_out.get(tensor)
        if n is None:
            return False
        if n.op_type == "DequantizeLinear":
            return True
        if n.op_type not in LAYOUT_OPS or not n.input:
            return False
        tensor = n.input[0]
    return False


def parse_loader(log):
    """Returns (loads [(soname, path)], error lines). Every load record is kept, so a SONAME
    loaded twice from different places is visible."""
    loads, errors = [], []
    for line in log.splitlines():
        m = re.search(r"object (\S+) loaded; real soname: (\S+) loaded from: (\S+)", line)
        if m:
            loads.append((m.group(1), m.group(3)))
        elif re.search(r"could not|cannot|unable to|not found|fatal|failed", line, re.I) \
                and not re.search(r"trying|success|No such file", line, re.I):
            errors.append(line.strip())
    return loads, sorted(set(errors))


def verify(bundle, ref_dir, image):
    bundle, res = Path(bundle), Path(bundle) / "results"
    manifest = json.loads((bundle / "manifest.json").read_text())
    rc = int((res / "rc.txt").read_text())
    log = (res / "loader.log").read_text(errors="replace") if (res / "loader.log").exists() else ""
    guest = json.loads((res / "guest.json").read_text()) if (res / "guest.json").exists() else {}
    gdir = guest.get("staging_dir", "")
    prefixes = tuple(p + "/lib/" for p in {gdir, guest.get("real_dir", gdir)} if p)
    loads, loader_errors = parse_loader(log)
    loaded = dict(loads)
    v = {"case": bundle.name, "rc": rc, "checks": {}}

    # 1. loader / missing library diagnosis
    # Only a FATAL load, or a SONAME that failed to open and was never found later, is missing.
    # Search-path misses for libraries the loader then found (e.g. libc in /proc/boot) are not.
    found = set(loaded) | set(re.findall(r"libs: (\S+): found; real path", log))
    fatal = set(re.findall(r"FATAL: Could not load library (\S+)", log))
    failed = {Path(p).name for p in re.findall(r"(\S+\.so[^\s:]*): open failed \(No such file", log)}
    not_found = failed - found
    run_errors = [l.split("QV_ERROR:", 1)[1].strip() for l in log.splitlines() if "QV_ERROR:" in l]
    # A FATAL line names the library. Without one, a process that died before qv_run could report
    # an error points at the unresolved names; once qv_run reported, those were optional loads.
    signaled = rc > 128 and not fatal  # the shell reports 128+N for a process killed by signal N
    if signaled:
        run_errors.append(f"terminated by signal {rc - 128}")
    missing = sorted(fatal) if fatal else sorted(not_found) if rc != 0 and not run_errors else []
    v["checks"]["loader"] = {
        "pass": not missing and not (rc != 0 and not run_errors and loader_errors),
        "optional_not_found": sorted(not_found - set(missing)),
        "missing": [{"soname": so, "supplied_by": next((p["supplied_by"] for p in manifest["preflight_missing"]
                                                        if p["soname"] == so), package_for(so))} for so in missing],
        "other_load_errors": loader_errors[:10],
        "preflight_missing": manifest["preflight_missing"]}
    target_ort = None
    if (res / "run.stdout").exists():
        for line in reversed((res / "run.stdout").read_text(errors="replace").splitlines()):
            try:
                target_ort = json.loads(line).get("ort_version")
                break
            except json.JSONDecodeError:
                continue
    v["checks"]["run"] = {"pass": rc == 0, "rc": rc, "errors": run_errors[:5], "target_onnxruntime": target_ort}
    if rc != 0:
        v["pass"] = False
        return v

    # 2. provenance: every loaded library comes from the bundle (and is in its manifest) or from the image
    bundle_files = {l["soname"]: l for l in manifest["libs"]}
    strays, from_bundle, from_image = [], [], []
    image_paths = set(image.get("paths", [])) or {f"{d}/{n}" for n, d in
                                                  ((n, p.rsplit("/", 1)[0]) for n, p in image["libs"].items())}
    hashes = guest.get("loaded_sha256", guest.get("image_lib_sha256", {}))
    owners = guest.get("apk_owners", {})
    apk_meta = load_apk_meta(manifest["apk_index"]) if owners and manifest.get("apk_index") else {}
    cands = manifest.get("image_candidates", {})
    image_libs, unverified = [], []
    dup = sorted({so for so, _ in loads if len({p for s, p in loads if s == so}) > 1})
    strays += [f"{so} loaded from more than one path" for so in dup]
    for so, path in sorted(loaded.items()):
        if path.startswith(prefixes):
            entry = bundle_files.get(so)
            if not entry or Path(path).name not in (entry["file"], so):
                strays.append(f"{so} <- {path} (not this bundle's manifest entry)")
            elif path not in hashes:
                unverified.append(so)
                from_bundle.append(so)
            elif hashes[path] != entry["sha256"]:
                strays.append(f"{so} <- {path} (bytes differ from the manifest)")
            else:
                from_bundle.append(so)
        elif path in image_paths:
            from_image.append(so)
            c = manifest.get("store_index", {}).get(so) or (
                {**cands[so], "sha256": cands[so]["store_sha256"]} if so in cands else None)
            h = hashes.get(path)
            owner = owners.get(path)
            if h is None:
                unverified.append(so)
            if owner:  # the target's apk database names the installed package
                lic = apk_meta.get(owner, {}).get("license") or (c["license"] if c and c["package"] == owner else "")
                ident = {"package": owner, "license": lic or "UNKNOWN", "match": "target apk database"}
                if c and c["package"] != owner and pkg_name(c["package"]) == pkg_name(owner):
                    ident["store_candidate"] = c["package"]  # same package, another version or revision
                elif c and c["package"] == owner and h and h != c["sha256"]:
                    ident["store_candidate"] = c["package"] + " (same version, different bytes)"
            elif h is None:
                ident = {"package": None, "license": None, "match": "unhashed (no digest from the target)"}
            elif c and h == c["sha256"]:
                ident = {"package": c["package"], "license": c["license"], "match": "content"}
            elif c:
                ident = {"package": None, "license": None, "match": f"differs from {c['package']}"}
            else:
                ident = {"package": None, "license": None, "match": "not apk-managed; no store candidate"}
            image_libs.append({"soname": so, "path": path, "sha256": h, **ident})
        else:
            strays.append(f"{so} <- {path}")
    unused = sorted(set(bundle_files) - set(from_bundle))
    # DT_NEEDED libraries load at process start, so every closure library must appear in the trace;
    # an absent one means the trace is incomplete (or the library was never loaded).
    not_traced = sorted((set(bundle_files) | set(manifest.get("from_image", {}))) - set(loaded))
    strays += [f"{so} is in the closure but absent from the loader trace" for so in not_traced]
    v["checks"]["provenance"] = {"pass": not strays and not unverified and bool(loaded), "loaded": len(loaded),
                                 "bytes_unverified": unverified,
                                 "from_bundle": len(from_bundle), "from_image": len(from_image), "strays": strays,
                                 "bundled_but_not_loaded": unused, "image_libraries": image_libs}

    # 3. parity against the same-version host reference
    got, want = read_spec(res / "out"), read_spec(ref_dir)
    worst, ok, mismatched = 0.0, set(got) == set(want), []
    for k in want:
        if k not in got or got[k].shape != want[k].shape or got[k].dtype != want[k].dtype:
            ok = False
            mismatched.append(k)
            continue
        if want[k].dtype.kind in "biu":  # integer and bool outputs must match exactly
            if not np.array_equal(got[k], want[k]):
                ok = False
                mismatched.append(k)
            continue
        g, w = got[k].astype(np.float64), want[k].astype(np.float64)
        if g.size == 0:
            continue
        same_nonfinite = (np.isnan(g) & np.isnan(w)) | (np.isinf(g) & (g == w))
        diff = np.where(same_nonfinite, 0.0, np.abs(g - w))
        good = bool(np.isfinite(diff).all() and ((diff <= ATOL + RTOL * np.abs(np.where(same_nonfinite, 0, w))).all()))
        if not good:
            ok = False
            mismatched.append(k)
        worst = max(worst, float(np.nan_to_num(diff, nan=np.inf, posinf=np.inf).max()))
    v["checks"]["parity"] = {"pass": ok, "max_abs_diff": worst if np.isfinite(worst) else "non-finite",
                             "atol": ATOL, "rtol": RTOL,
                             "mismatched_outputs": mismatched}

    # 4. quantized execution: declared quantization must show up as executed integer kernels
    declared, unwrapped, control_flow, wrapped_names = model_quant_info(bundle / "model.onnx")
    profs = sorted(res.glob("prof*.json"))
    nodes, providers = {}, set()  # distinct executed node -> op type
    if profs:
        for ev in json.loads(profs[-1].read_text()):
            if ev.get("cat") == "Node" and ev.get("name", "").endswith("_kernel_time"):
                args = ev.get("args", {})
                op = args.get("op_name", "?")
                name = ev["name"][:-len("_kernel_time")]
                nodes[name if name else f"<unnamed {op} #{len(nodes)}>"] = op
                if op in INT_KERNELS:
                    providers.add(args.get("provider", "?"))
    ops = {}
    for op in nodes.values():
        ops[op] = ops.get(op, 0) + 1
    int_ops = {k: n for k, n in ops.items() if k in INT_KERNELS}
    float_ops = {k: n for k, n in ops.items() if k in FLOAT_HEAVY}
    n_float = sum(float_ops.values())
    # A QDQ-wrapped node that ran as a float kernel under its own name fell back, whatever the totals say.
    fell_back = sorted(name for name, op in nodes.items() if op in FLOAT_HEAVY and name in wrapped_names)
    if not declared:
        qpass, why = True, "model declares no quantization"
    elif not profs:
        qpass, why = False, "no kernel profile: execution cannot be established"
    elif not int_ops:
        qpass, why = False, "no integer kernels executed: the quantized model ran as float math"
    elif providers - {"CPUExecutionProvider"}:
        qpass, why = False, f"integer kernels on unexpected providers {sorted(providers)}"
    elif fell_back:
        qpass, why = False, (f"{len(fell_back)} quantized node{'s' if len(fell_back) > 1 else ''} ran as float "
                             f"kernels: {', '.join(fell_back[:4])}")
    elif n_float > unwrapped:
        qpass, why = False, f"{n_float} float compute kernels ran, but only {unwrapped} compute nodes are not QDQ-wrapped"
    else:
        qpass, why = True, "integer kernels executed; no unexplained float fallback"
    if declared and control_flow:
        why += " (approximate: the graph has control flow, so untaken branches count toward the float budget)"
    v["checks"]["quantized_execution"] = {
        "applicable": bool(declared), "declared_ops": declared, "profile": profs[-1].name if profs else None,
        "counting": "distinct executed nodes",
        "integer_kernels": int_ops, "float_heavy_kernels": float_ops, "unwrapped_compute_nodes": unwrapped,
        "fell_back_nodes": fell_back,
        "pass": qpass, "reason": why}

    # 5. license policy over everything the process loaded: bundled packages, plus image libraries
    #    identified by content. Unidentified image libraries are listed, never silently passed.
    deny = manifest["license_policy"]["deny"]
    pkgs = [{"package": f'{p["name"]}-{p["version"]}', "license": p["license"], "source": "bundle"}
            for p in manifest["packages"]]
    for il in image_libs:
        if il["package"] and il["package"] not in {p["package"] for p in pkgs}:
            pkgs.append({"package": il["package"], "license": il["license"], "source": f"image ({il['match']})"})
    flags = license_flags(pkgs, deny, manifest["license_policy"].get("deny_unknown", False))
    v["checks"]["license_policy"] = {"pass": not flags, "deny": deny, "flags": flags, "packages": pkgs,
                                     "unidentified_image_libraries": [il["soname"] for il in image_libs
                                                                      if not il["package"]]}
    v["footprint"] = {"bundle_libs": len(manifest["libs"]), "packages": len(manifest["packages"]),
                      "bytes": manifest["bytes"], "libs_loaded": len(loaded)}
    v["pass"] = all(c["pass"] for k, c in v["checks"].items() if k != "license_policy") and not flags
    return v


# ---------------------------------------------------------------- check (one command, CI gate)

ONNX_TO_NUMPY = {1: np.float32, 7: np.int64, 6: np.int32, 2: np.uint8, 9: np.bool_}


def random_inputs(model, seed, out, int_high=100, batch=1):
    """Inputs from the model's own signature: symbolic dims become `batch`, floats are N(0,1),
    integers are uniform in [0, int_high) (pass the vocabulary size for token ids)."""
    import onnx
    m = onnx.load(str(model), load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    rng = np.random.default_rng(seed)
    tensors = {}
    for i in m.graph.input:
        if i.name in inits:
            continue
        tt = i.type.tensor_type
        if tt.elem_type not in ONNX_TO_NUMPY:
            raise ValueError(f"input {i.name}: element type {tt.elem_type} is not supported")
        shape = [d.dim_value if d.HasField("dim_value") else batch for d in tt.shape.dim]
        dt = ONNX_TO_NUMPY[tt.elem_type]
        if dt == np.float32:
            tensors[i.name] = rng.standard_normal(shape).astype(np.float32)
        elif dt == np.bool_:
            tensors[i.name] = rng.random(shape) < 0.5
        else:
            high = min(int_high, int(np.iinfo(dt).max) + 1)
            tensors[i.name] = rng.integers(0, high, size=shape).astype(dt)
    write_spec(out, tensors, stem="in")
    return out


def default_ref_python():
    legacy = Path.home() / "ort124-venv/bin/python"
    return str(legacy if legacy.exists() else sys.executable)


def reject_external_data(model):
    """A model whose weights live in side files would be staged without them: refuse it up front."""
    import onnx
    m = onnx.load(str(model), load_external_data=False)
    ext = [t.name for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
    if ext:
        raise ValueError(f"{Path(model).name} keeps {len(ext)} tensors in external data files, which qverify does "
                         f"not stage yet; save the model as a single file")


def host_reference(model, inputs, out, opt, python):
    r = subprocess.run([str(python), str(Path(__file__).resolve().parent / "reference.py"), "--model", str(model),
                        "--in", str(inputs), "--out", str(out), "--opt", opt, "--threads", "1"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"host reference failed: {r.stderr[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_on_guest(ip, image, model, inputs, ref_dir, out, case, opt="all", omit=None, deny=None,
                   deny_unknown=False, require_quantized=False, runner=None, store=None, index=None,
                   host_ort=None):
    """Bundle, run on a booted guest, verify, and write verdict.json + report.md into `out`.
    The guest staging directory is unique per call, so concurrent checks never share one."""
    case = (re.sub(r"[^A-Za-z0-9_-]", "_", case)[:40] or "case") + "-" + uuid.uuid4().hex[:8]
    runner = runner or ROOT / "build/qverify/qv_run"
    store = store or [str(APK_ROOT / "closure/extract"), str(APK_ROOT / "8.0.5-x86_64/store")]
    index = index or str(APK_ROOT / "index")
    manifest = make_bundle(model, inputs, runner, image, store, index, out, omit=omit, deny=deny,
                           deny_unknown=deny_unknown)
    run_bundle(out, ip, case, opt)
    v = verify(out, ref_dir, image)
    q = v["checks"].get("quantized_execution")
    if require_quantized and q is not None and not q["applicable"]:
        q["pass"], q["reason"] = False, "--require-quantized, but the model declares no quantization"
        v["pass"] = False
    if host_ort and "run" in v["checks"] and v["checks"]["run"]["pass"]:
        tgt = v["checks"]["run"].get("target_onnxruntime")
        v["checks"]["runtime_version"] = {"pass": tgt == host_ort, "host_reference": host_ort, "target": tgt}
        v["pass"] = v["pass"] and tgt == host_ort
    v["opt"], v["model"] = opt, str(model)
    (Path(out) / "verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    (Path(out) / "report.md").write_text(render_report(v, manifest, image))
    return v, manifest


def fix_hints(v, manifest, results="results"):
    """Returns (fixes, advisories): fixes explain failing checks; advisories are findings that do
    not fail the gate."""
    c, fixes, adv = v["checks"], [], []
    lo = c.get("loader", {})
    for m in lo.get("missing", []):
        fixes.append(f"`{m['soname']}` is missing on the target: add `{m['supplied_by']}` to the bundle or install it "
                     f"on the image.")
    if lo and not lo["pass"] and not lo.get("missing"):
        fixes.append(f"The dynamic loader reported errors: see `{results}/loader.log` (" +
                     "; ".join(lo.get("other_load_errors", [])[:2]) + ").")
    rv = c.get("runtime_version")
    if rv and not rv["pass"]:
        fixes.append(f"The host reference ran onnxruntime {rv['host_reference']} but the target runs {rv['target']}: "
                     f"use a host onnxruntime of the target's version (`--ref-python`).")
    if c.get("run") and not c["run"]["pass"] and lo.get("pass", True):
        fixes.append("The model failed on the target: " + "; ".join(c["run"]["errors"][:2] or [f"see {results}/loader.log"]))
    pv = c.get("provenance", {})
    for st in pv.get("strays", []):
        fixes.append(f"Unexpected library load: {st}. Remove stale copies from `LD_LIBRARY_PATH` or the image, "
                     f"or rebuild the bundle.")
    if pv.get("bytes_unverified"):
        fixes.append(f"No digest from the target for {', '.join(pv['bytes_unverified'][:5])}: the target needs "
                     f"`openssl` for byte-level provenance.")
    skew = {}
    for il in pv.get("image_libraries", []):
        if il.get("store_candidate"):
            skew.setdefault((il["package"], il["store_candidate"]), []).append(il["soname"])
    for (pkg, cand), sonames in skew.items():
        adv.append(f"The image's {', '.join(f'`{so}`' for so in sonames)} belong{'s' if len(sonames) == 1 else ''} to "
                   f"`{pkg}` (target apk database); the onnxruntime apk set ships `{cand}`. onnxruntime runs against "
                   f"the image's copy. Confirm this pairing is one you have tested, or install the matching package "
                   f"on the image.")
    for il in pv.get("image_libraries", []):
        if il.get("store_candidate"):
            continue
        elif str(il.get("match", "")).startswith("differs from"):
            adv.append(f"The image's `{il['soname']}` ({il['path']}) differs in bytes from the copy in "
                       f"`{il['match'][len('differs from '):]}`, which the onnxruntime apk set ships. onnxruntime runs "
                       f"against the image's copy. Different bytes alone don't show a version or ABI problem; "
                       f"confirm that this pairing is one you have tested.")
    pa = c.get("parity", {})
    if pa and not pa["pass"]:
        fixes.append(f"Outputs differ from the host reference ({', '.join(pa.get('mismatched_outputs', [])) or 'see '}"
                     f"; max |Δ| {pa['max_abs_diff']}). Use the same onnxruntime version and graph options on host and "
                     f"target.")
    q = c.get("quantized_execution", {})
    if q and not q["pass"]:
        if "no integer kernels" in q.get("reason", ""):
            fixes.append("The quantized model ran as float math. Check that graph optimizations are enabled "
                         "(`ORT_ENABLE_ALL`/`EXTENDED`) and that the QDQ pattern is supported on the CPU provider.")
        else:
            fixes.append(f"Quantized execution: {q.get('reason')}. Inspect `{results}/prof*.json` for the nodes that "
                         f"fell back to float.")
    lp = c.get("license_policy", {})
    src = {p["package"]: p.get("source", "bundle") for p in lp.get("packages", [])}
    for f in lp.get("flags", []):
        where = src.get(f["package"], "bundle")
        tail = ("It is part of the target image, not your bundle: check the image's terms for it."
                if where.startswith("image") else "Review the obligations, or replace the dependency.")
        fixes.append(f"License policy: the apk metadata of `{f['package']}` declares `{f['license']}` (matched "
                     f"{', '.join(f['matched'])}). This is a package-level match; which component's license applies "
                     f"depends on what is used. {tail}")
    if lp.get("unidentified_image_libraries"):
        adv.append(f"{len(lp['unidentified_image_libraries'])} image libraries have no apk match "
                   f"({', '.join(lp['unidentified_image_libraries'][:6])}); they are listed, not license-checked.")
    for so in lo.get("optional_not_found", []):
        adv.append(f"Optional library `{so}` was looked for and not found; the run did not need it.")
    return fixes, adv


def render_report(v, manifest, image, results="results", rows_only=False):
    c = v["checks"]
    ok = lambda x: "PASS" if x else "FAIL"
    lines = [f"# qverify report: `{Path(v.get('model', 'model')).name}`", "",
             f"**Verdict: {ok(v['pass'])}** on `{image['uname']}` (graph optimizations: `{v.get('opt', 'all')}`)", "",
             "| Check | Result | Detail |", "| --- | --- | --- |"]
    detail = {
        "loader": lambda x: ", ".join(f"missing `{m['soname']}` ({m['supplied_by']})" for m in x["missing"]) or "all libraries resolved",
        "run": lambda x: f"rc {x['rc']}" + (f": {x['errors'][0]}" if x["errors"] else ""),
        "provenance": lambda x: (f"{x['loaded']} loaded: {x['from_bundle']} bundled, {x['from_image']} from the image; "
                                 f"{len(x.get('bytes_unverified', []))} without a digest; {len(x['strays'])} unexpected"),
        "runtime_version": lambda x: f"host reference {x['host_reference']}, target {x['target']}",
        "parity": lambda x: (f"max abs diff {x['max_abs_diff'] if isinstance(x['max_abs_diff'], str) else format(x['max_abs_diff'], '.3g')}"
                             f" (atol {x['atol']}, rtol {x['rtol']})"
                             + (f"; mismatched: {', '.join(x['mismatched_outputs'])}" if x.get("mismatched_outputs") else "")),
        "quantized_execution": lambda x: x.get("reason", "") + (
            " (" + ", ".join(f"`{k}` ×{n}" for k, n in sorted(x["integer_kernels"].items())) + ")"
            if x.get("pass") and x.get("integer_kernels") else
            " (" + ", ".join(f"`{k}` ×{n}" for k, n in sorted(x["float_heavy_kernels"].items())) + ")"
            if not x.get("pass") and x.get("float_heavy_kernels") and not x.get("integer_kernels") else ""),
        "license_policy": lambda x: (f"{len(x['flags'])} flagged of {len(x['packages'])} packages; "
                                     f"{len(x.get('unidentified_image_libraries', []))} image libraries unidentified"),
    }
    rows = [(k.replace("_", " "), x["pass"], detail.get(k, lambda _: "")(x)) for k, x in c.items()]
    if rows_only:
        return rows
    for name, passed, det in rows:
        lines.append(f"| {name} | {ok(passed)} | {det} |")
    fixes, adv = fix_hints(v, manifest, results)
    if fixes:
        lines += ["", "## Fix hints (failing checks)", ""] + [f"- {h}" for h in fixes]
    if adv:
        lines += ["", "## Advisories (not failing)", ""] + [f"- {h}" for h in adv]
    pv = c.get("provenance")
    if pv:
        lines += ["", "## Image libraries the model's process loads", "",
                  "Attribution: the target's own apk database (`apk info -W`) where it knows the file; otherwise "
                  "byte equality with the one candidate file in the local apk store.", "",
                  "| SONAME | Path | Attribution |",
                  "| --- | --- | --- |"]
        lines += [f"| `{il['soname']}` | `{il['path']}` | {il['package'] or il['match']} |" for il in pv["image_libraries"]]
    q = c.get("quantized_execution")
    if q and (q["integer_kernels"] or q["float_heavy_kernels"]):
        lines += ["", "## Executed compute kernels (from the onnxruntime profile)", "",
                  "Integer: " + (", ".join(f"`{k}` ×{n}" for k, n in sorted(q["integer_kernels"].items())) or "none"),
                  "", "Float: " + (", ".join(f"`{k}` ×{n}" for k, n in sorted(q["float_heavy_kernels"].items())) or "none")]
    lp = c.get("license_policy")
    if lp:
        flagged = {f["package"] for f in lp["flags"]}
        by_lic = {}
        for p in lp["packages"]:
            by_lic.setdefault(p["license"] or "(none)", []).append(p)
        lines += ["", f"## Licenses (deny: {', '.join(lp['deny']) or 'nothing'})", "",
                  "| License (apk metadata) | Packages | Examples |", "| --- | --- | --- |"]
        for lic, ps in sorted(by_lic.items(), key=lambda kv: (not any(p["package"] in flagged for p in kv[1]),
                                                               -len(kv[1]), kv[0])):
            mark = " **(flagged)**" if any(p["package"] in flagged for p in ps) else ""
            names = ", ".join(f"`{p['package']}`" for p in ps[:3]) + (f", … (+{len(ps) - 3})" if len(ps) > 3 else "")
            lines.append(f"| {lic}{mark} | {len(ps)} | {names} |")
        lines += ["", "<details><summary>Every package</summary>", "", "| Package | License | Source |",
                  "| --- | --- | --- |"]
        lines += [f"| `{p['package']}`{' **(flagged)**' if p['package'] in flagged else ''} | {p['license']} | {p['source']} |"
                  for p in lp["packages"]]
        lines += ["", "</details>"]
    fp = v.get("footprint")
    if fp:
        lines += ["", f"Footprint: {fp['bundle_libs']} bundled libraries from {fp['packages']} apks "
                      f"({fp['bytes'] / 1e6:.1f} MB); {fp['libs_loaded']} libraries loaded in total."]
    return "\n".join(lines) + "\n"


def console_summary(v, manifest, image, report_path, color=None):
    """The short form printed by `check`: verdict, one line per check, fix hints, advisories."""
    color = (sys.stdout.isatty() or bool(os.environ.get("FORCE_COLOR"))) if color is None else color
    paint = (lambda code, t: f"\033[{code}m{t}\033[0m") if color else (lambda code, t: t)
    tag = lambda ok: paint("1;32", "PASS") if ok else paint("1;31", "FAIL")
    lines = [f"qverify: {Path(v.get('model', 'model')).name} on {image.get('uname', '?')}",
             f"         graph optimizations: {v.get('opt', 'all')}", ""]
    width = max(60, min(shutil.get_terminal_size((100, 24)).columns, 120) - 1)
    for name, passed, detail in render_report(v, manifest, image, rows_only=True):
        body = textwrap.wrap(detail.replace("`", ""), width - 29) or [""]
        lines.append(f"  {tag(passed)}  {name:<20} {body[0]}")
        lines += [" " * 29 + more for more in body[1:]]
    fixes, adv = fix_hints(v, manifest, "bundle/results")
    if fixes:
        lines.append("")
        lines.append(paint("1", "Fix:"))
        for h in fixes:
            lines += textwrap.wrap(h.replace("`", ""), width, initial_indent="  - ", subsequent_indent="    ")
    if adv:
        lines += ["", f"{len(adv)} advisor{'y' if len(adv) == 1 else 'ies'} (not failing): see the report"]
    lines += ["", f"VERDICT: {tag(v['pass'])}   report: {report_path}"]
    return "\n".join(lines)


def acquire_slot(first=7, last=31):
    """Lock a free guest slot, so concurrent checks never share (or stop) each other's VM."""
    import fcntl
    for n in range(first, last + 1):
        f = open(qnxvm.slot_dir(n) / "check.lock", "w")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            continue
        if qnxvm.pid_of(n):  # a VM someone booted by hand: leave it alone
            f.close()
            continue
        return n, f
    raise RuntimeError("no free guest slot")


def cmd_check(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("report.md", "report.html", "verdict.json"):  # never leave an old verdict behind an error
        (out / stale).unlink(missing_ok=True)
    slot, lock, own = None, None, False
    try:
        reject_external_data(a.model)
        inputs = Path(a.inputs) if a.inputs else random_inputs(a.model, a.random_inputs, out / "inputs", a.int_high)
        ref = host_reference(a.model, inputs, out / "reference", a.opt, a.ref_python)
        if a.ip:
            ip = a.ip
        else:
            slot, lock = acquire_slot() if a.slot == "auto" else (int(a.slot), None)
            own = True
            qnxvm.start(slot, qnxvm.BASE, snapshot=True)
            ip = qnxvm.wait_ssh(slot)[0]
        image = probe_image(ip)
        v, manifest = check_on_guest(ip, image, a.model, inputs, out / "reference", out / "bundle", a.name or out.name,
                                     opt=a.opt, omit=a.omit, deny=a.deny, deny_unknown=a.deny_unknown,
                                     require_quantized=a.require_quantized, host_ort=ref.get("onnxruntime"),
                                     runner=a.runner, store=a.store, index=a.index)
    except Exception as e:  # exit 2: the check itself could not run
        err = {"pass": False, "error": f"{type(e).__name__}: {e}", "model": str(a.model)}
        (out / "verdict.json").write_text(json.dumps(err, indent=2) + "\n")
        (out / "report.md").write_text(f"# qverify report: `{Path(a.model).name}`\n\n**Verdict: ERROR**: the check "
                                       f"could not run.\n\n```\n{err['error']}\n```\n")
        print(f"qverify: error: {err['error']}", file=sys.stderr)
        sys.exit(2)
    finally:
        if own:
            qnxvm.stop(slot)
        if lock:
            lock.close()
    (out / "verdict.json").write_text((out / "bundle" / "verdict.json").read_text())
    (out / "report.md").write_text(render_report(v, manifest, image, results="bundle/results"))
    (out / "report.html").write_text(render_html(
        v, render_report(v, manifest, image, rows_only=True), *fix_hints(v, manifest, "bundle/results"), image))
    if getattr(a, "verbose", False):
        print((out / "report.md").read_text())
    else:
        print(console_summary(v, manifest, image, out / "report.md"))
    sys.exit(0 if v["pass"] else 1)


def cmd_verify(a):
    image = json.loads(Path(a.image).read_text())
    v = verify(a.bundle, a.ref, image)
    (Path(a.bundle) / "verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    print(json.dumps({"case": v["case"], "pass": v["pass"],
                      **{k: c["pass"] for k, c in v["checks"].items()}}))
    sys.exit(0 if v["pass"] else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--slot", type=int, default=5)
    p.add_argument("--out", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--model", required=True)
    b.add_argument("--inputs", required=True)
    b.add_argument("--runner", default=str(ROOT / "build/qverify/qv_run"))
    b.add_argument("--image", required=True)
    b.add_argument("--store", nargs="+", default=[str(APK_ROOT / "closure/extract"),
                                                    str(APK_ROOT / "8.0.5-x86_64/store")])
    b.add_argument("--index", default=str(APK_ROOT / "index"))
    b.add_argument("--omit", nargs="*")
    b.add_argument("--deny", nargs="*")
    b.add_argument("--deny-unknown", action="store_true")
    b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bundle", required=True)
    r.add_argument("--ip", required=True)
    r.add_argument("--case", required=True)
    r.add_argument("--opt", choices=["all", "disable"], default="all")
    v = sub.add_parser("verify")
    v.add_argument("--bundle", required=True)
    v.add_argument("--ref", required=True)
    v.add_argument("--image", required=True)
    c = sub.add_parser("check", help="probe, bundle, reference, run and verify in one step (CI gate)")
    c.add_argument("--model", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--inputs", help="tensor directory (spec.txt)")
    g.add_argument("--random-inputs", type=int, metavar="SEED", help="generate inputs from the model signature")
    c.add_argument("--int-high", type=int, default=100, help="integer inputs are drawn from [0, INT_HIGH)")
    c.add_argument("--opt", choices=["all", "disable"], default="all")
    c.add_argument("--require-quantized", action="store_true")
    c.add_argument("--deny", nargs="*", default=[], help="license ids to deny, glob patterns (e.g. 'GPL-3.0*')")
    c.add_argument("--deny-unknown", action="store_true", help="also fail packages that declare no license (image libraries that no package owns "
                                             "are listed in the report, never judged)")
    c.add_argument("--ref-python", default=default_ref_python(),
                   help="Python with the host onnxruntime matching the target's version "
                        "(default: this interpreter, or ~/ort124-venv if it exists)")
    c.add_argument("--verbose", action="store_true", help="print the full report instead of the summary")
    c.add_argument("--slot", default="auto", help="guest slot number, or 'auto' to lock a free one")
    c.add_argument("--ip", help="use an already booted guest instead of cold-booting one")
    c.add_argument("--omit", nargs="*", help="leave these SONAMEs out of the bundle (negative-control testing)")
    c.add_argument("--name", help="case name (default: the --out folder name)")
    c.add_argument("--runner", default=str(ROOT / "build/qverify/qv_run"))
    c.add_argument("--store", nargs="+", default=[str(APK_ROOT / "closure/extract"),
                                                    str(APK_ROOT / "8.0.5-x86_64/store")])
    c.add_argument("--index", default=str(APK_ROOT / "index"))
    c.add_argument("--out", help="output folder (default: qverify-out/<model name>)")
    a = ap.parse_args()
    if a.cmd == "check" and not a.out:
        a.out = str(Path("qverify-out") / Path(a.model).stem)
    try:
        {"probe": cmd_probe, "bundle": cmd_bundle, "run": cmd_run, "verify": cmd_verify, "check": cmd_check}[a.cmd](a)
    except SystemExit:
        raise
    except Exception as e:  # CI exit code 2: the check itself could not run
        print(f"qverify: error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
