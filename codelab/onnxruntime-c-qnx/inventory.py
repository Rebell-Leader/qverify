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
