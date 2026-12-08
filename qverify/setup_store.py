#!/usr/bin/env python3
"""Build qverify's local package store from QNX's public apk repository.

  python3 qverify/setup_store.py [--apk-root ~/qnx-apk]

Runs in the dev container with the SDP environment sourced (it needs `readelf` and
$QNX_TARGET). It downloads, from https://repo.oss.qnx.com:
  * the APKINDEX files of the 8.0.5 and 8.0.3 repositories (package names, versions, licenses)
  * onnxruntime and onnxruntime-dev (headers for the cross-build)
  * the packages that supply onnxruntime's shared-library closure, following DT_NEEDED
    instead of the packages' declared (build-time) dependencies

Every package is checked against the sha256 pinned in qverify/apks-x86_64.sha256. A mismatch
stops the setup, and so does a package that is not in the list (the repository has moved on
since the list was made), unless you pass --allow-unpinned to accept it knowingly.
Nothing downloaded is executed on the host: apks are unpacked into their own folders and
only read with readelf.

Resulting layout, which `qverify check` and the Makefile use by default:
  <apk-root>/index/<repo>/APKINDEX.tar.gz
  <apk-root>/8.0.5-x86_64/extract/{ort,ort-dev}     headers and library for qcc
  <apk-root>/8.0.5-x86_64/store/onnxruntime-<v>/    the runtime package
  <apk-root>/closure/extract/<package>-<version>/   one folder per closure package
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://repo.oss.qnx.com"
REPOS = ["8.0.5/extra", "8.0.5/core", "8.0.3/extra", "8.0.3/core"]  # preference order
ORT_REPO, ORT_VERSION = "8.0.5/extra", "1.24.4-r0"
PINS = Path(__file__).resolve().parent / "apks-x86_64.sha256"

# QNX's APKINDEX carries no so: provides, so map a SONAME to its package by the repo's
# naming rules. A wrong guess cannot pass silently: every DT_NEEDED is re-checked below.
SONAME_PACKAGE = {
    "libprotobuf": "libprotobuf", "libprotobuf-lite": "libprotobuf-lite",
    "libutf8_range": "libutf8-range", "libutf8_validity": "libutf8-range",
    "libonnx": "onnx", "libonnx_proto": "onnx", "libre2": "re2", "libflatbuffers": "flatbuffers",
    "libicuuc": "icu-libs", "libicui18n": "icu-libs", "libicudata": "icu-data",
    "libiconv": "libiconv", "libcharset": "libiconv",
    "libc++": "libc++", "libc++abi": "libc++", "libunwind": "libunwind", "libz": "zlib-ng",
}


def package_for(so):
    base = so.split(".so")[0]
    if base.startswith("libabsl_"):
        return "abseil-cpp-" + base[len("libabsl_"):].replace("_", "-")
    return SONAME_PACKAGE.get(base)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pins():
    pins = {}
    if PINS.exists():
        for line in PINS.read_text().split("\n"):
            f = line.split()
            if len(f) == 2 and not line.startswith("#"):
                pins[f[1]] = f[0]
    return pins


class Fetcher:
    def __init__(self):
        self.pins, self.unpinned, self.downloaded = load_pins(), [], 0

    def get(self, url, dst, pinned=True):
        dst = Path(dst)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.rename(dst)
            self.downloaded += 1
        if pinned:
            want = self.pins.get(dst.name)
            if want is None:
                self.unpinned.append(dst.name)
            elif sha256(dst) != want:
                sys.exit(f"checksum mismatch for {dst} (expected {want}); delete the file and retry")
        return dst


def unpack(apk, dst):
    """Unpack an apk (a gzip tarball) into its own folder; metadata entries and unsafe paths are skipped."""
    dst = Path(dst)
    if dst.exists() and any(dst.iterdir()):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(apk) as t:
        members = [m for m in t.getmembers() if not m.name.startswith(".")
                   and not os.path.isabs(m.name) and ".." not in Path(m.name).parts]
        t.extractall(dst, members=members, filter="data")
    return dst


def vkey(v):
    return [int(x) for x in re.findall(r"\d+", v)]


def load_index(root, fetcher):
    """Package name -> newest record in the first repository (preference order) that has it."""
    providers = {}
    for repo in REPOS:
        tgz = root / "index" / repo.replace("/", "-") / "APKINDEX.tar.gz"
        fetcher.get(f"{BASE}/{repo}/x86_64/APKINDEX.tar.gz", tgz, pinned=False)
        with tarfile.open(tgz) as t:
            text = t.extractfile("APKINDEX").read().decode()
        for blk in text.strip().split("\n\n"):
            d = {}
            for line in blk.splitlines():
                if len(line) > 2 and line[1] == ":":
                    d.setdefault(line[0], []).append(line[2:])
            if "P" not in d:
                continue
            rec = {"repo": repo, "name": d["P"][0], "version": d["V"][0], "size": int(d.get("S", ["0"])[0]),
                   "license": d.get("L", [""])[0], "upstream": d.get("U", [""])[0]}
            cur = providers.get(rec["name"])
            if cur is None or (cur["repo"] == repo and vkey(rec["version"]) > vkey(cur["version"])):
                providers[rec["name"]] = rec
    return providers


def needed(path):
    out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True).stdout
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apk-root", type=Path, default=Path.home() / "qnx-apk")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="accept packages that have no pinned checksum (they are listed)")
    a = ap.parse_args()
    if "QNX_TARGET" not in os.environ:
        sys.exit("QNX_TARGET is not set: source qnxsdp-env.sh from your QNX SDP 8.0 installation first")
    root, fetcher = a.apk_root, Fetcher()
    providers = load_index(root, fetcher)

    # 1. onnxruntime itself: runtime package for the store, runtime + dev for the cross-build
    ort_dir = root / "8.0.5-x86_64"
    key = f"onnxruntime-{ORT_VERSION}"
    rt = fetcher.get(f"{BASE}/{ORT_REPO}/x86_64/{key}.apk", ort_dir / f"{key}.apk")
    dev = fetcher.get(f"{BASE}/{ORT_REPO}/x86_64/onnxruntime-dev-{ORT_VERSION}.apk",
                      ort_dir / f"onnxruntime-dev-{ORT_VERSION}.apk")
    unpack(rt, ort_dir / "extract/ort")
    unpack(dev, ort_dir / "extract/ort-dev")
    unpack(rt, ort_dir / "store" / key)
    libs = [p for p in (ort_dir / "extract/ort/usr/lib").glob("libonnxruntime.so.*") if not p.is_symlink()]
    if len(libs) != 1:
        sys.exit(f"expected one libonnxruntime in {key}, found {len(libs)}")
    lib = libs[0]

    # 2. its shared-library closure. A library the SDP's target tree has is assumed present on
    #    the image; `qverify check` verifies that assumption against the real image on every run.
    target = Path(os.environ["QNX_TARGET"]) / "x86_64"
    sdp = {p.name for d in ("lib", "usr/lib") for p in (target / d).glob("*.so*")}
    out = root / "closure"
    have = {p.name for p in lib.parent.glob("*.so*")}
    queue, fetched, missing = list(needed(lib)), {}, []
    while queue:
        so = queue.pop()
        if so in sdp or so in have:
            continue
        rec = providers.get(package_for(so) or "")
        if not rec:
            missing.append(so)
            have.add(so)
            continue
        key = f'{rec["name"]}-{rec["version"]}'
        if key not in fetched:
            url = f'{BASE}/{rec["repo"]}/x86_64/{key}.apk'
            apk = fetcher.get(url, out / f"{key}.apk")
            xd = unpack(apk, out / "extract" / key)
            fetched[key] = {**rec, "url": url, "sha256": sha256(apk)}
            for l in (xd / "usr/lib").glob("*.so*"):
                have.add(l.name)
                if l.is_file() and not l.is_symlink():
                    queue.extend(needed(l))
        if so not in have:
            missing.append(so)
            have.add(so)

    manifest = {"root": str(lib), "packages": sorted(fetched.values(), key=lambda r: r["name"]),
                "satisfied_by_sdp": sorted(s for s in sdp if s in set(needed(lib))), "unresolved": missing}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(r["size"] for r in fetched.values())
    print(f"store ready in {root}: onnxruntime {ORT_VERSION} + {len(fetched)} closure packages "
          f"({total / 1e6:.1f} MB); {fetcher.downloaded} files downloaded this run")
    if fetcher.unpinned:
        names = ", ".join(sorted(set(fetcher.unpinned))[:8])
        if not a.allow_unpinned:
            sys.exit(f"{len(set(fetcher.unpinned))} packages have no pinned checksum ({names}): the repository has "
                     f"newer versions than qverify/apks-x86_64.sha256. Review them, then rerun with --allow-unpinned.")
        print(f"note: accepted {len(set(fetcher.unpinned))} unpinned packages: {names}")
    if missing:
        sys.exit(f"unresolved libraries: {missing}")


if __name__ == "__main__":
    main()
