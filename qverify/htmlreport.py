"""A self-contained HTML rendering of a qverify verdict (no scripts, no external assets)."""
import html
from pathlib import Path

CSS = """
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#16191d;--mute:#5b6470;--line:#dfe3e8;
--ok:#0a7d3c;--okbg:#e3f5ea;--bad:#b3261e;--badbg:#fbe6e4;--warn:#8a5a00;--warnbg:#fdf1d6;--code:#eef0f3}
@media (prefers-color-scheme:dark){:root{--bg:#0f1216;--card:#171b21;--ink:#e8ebef;--mute:#9aa4b1;
--line:#2a313a;--ok:#56d58a;--okbg:#12301f;--bad:#ff8a80;--badbg:#3a1a18;--warn:#f1c35b;--warnbg:#33290f;--code:#222831}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:960px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.sub{color:var(--mute);margin:0 0 18px;overflow-wrap:anywhere}
.verdict{display:flex;align-items:center;gap:14px;padding:16px 18px;border-radius:10px;font-weight:600;font-size:18px}
.verdict.ok{background:var(--okbg);color:var(--ok)}.verdict.bad{background:var(--badbg);color:var(--bad)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow-x:auto}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:9px 14px;border-bottom:1px solid var(--line);
vertical-align:top}tr:last-child td{border-bottom:0}th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;
color:var(--mute);font-weight:600}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:700}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.bad{background:var(--badbg);color:var(--bad)}
.note{padding:12px 16px;border-radius:10px;margin:8px 0}.note.fix{background:var(--badbg)}
.note.adv{background:var(--warnbg)}code{background:var(--code);padding:1px 5px;border-radius:4px;
font:13px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;overflow-wrap:anywhere}
.num{font-variant-numeric:tabular-nums}details{margin-top:10px}summary{cursor:pointer;color:var(--mute)}
footer{margin-top:32px;color:var(--mute);font-size:13px}
"""


def _md(text):
    """Inline `code` spans of our own Markdown strings -> HTML."""
    parts = html.escape(text).split("`")
    return "".join(p if i % 2 == 0 else f"<code>{p}</code>" for i, p in enumerate(parts))


def render_html(v, rows, fixes, advisories, image):
    """rows: [(check name, passed, detail)] as shown in the Markdown report."""
    e = html.escape
    ok = v["pass"]
    out = ["<!doctype html><html lang=en><meta charset=utf-8>",
           "<meta name=viewport content='width=device-width,initial-scale=1'>",
           f"<title>qverify: {e(Path(v.get('model', 'model')).name)}</title><style>{CSS}</style><main>",
           f"<h1>qverify report: <code>{e(Path(v.get('model', 'model')).name)}</code></h1>",
           f"<p class=sub>Target: {e(image.get('uname', '?'))} · graph optimizations: {e(v.get('opt', 'all'))}</p>",
           f"<div class='verdict {'ok' if ok else 'bad'}'>{'PASS' if ok else 'FAIL'}"
           f"<span style='font-weight:400'>{'every check passed' if ok else 'see the failing checks below'}</span></div>",
           "<h2>Checks</h2><div class=card><table><tr><th>Check<th>Result<th>Detail</tr>"]
    for name, passed, detail in rows:
        out.append(f"<tr><td>{e(name)}<td><span class='pill {'ok' if passed else 'bad'}'>"
                   f"{'PASS' if passed else 'FAIL'}</span><td>{_md(detail)}</tr>")
    out.append("</table></div>")
    if fixes:
        out.append("<h2>Fix hints</h2>" + "".join(f"<div class='note fix'>{_md(h)}</div>" for h in fixes))
    if advisories:
        out.append("<h2>Advisories (not failing)</h2>" + "".join(f"<div class='note adv'>{_md(h)}</div>" for h in advisories))
    c = v.get("checks", {})
    q = c.get("quantized_execution")
    if q and (q.get("integer_kernels") or q.get("float_heavy_kernels")):
        out.append("<h2>Executed compute kernels</h2><div class=card><table><tr><th>Kind<th>Kernels (distinct nodes)</tr>")
        for kind, key in (("Integer", "integer_kernels"), ("Float", "float_heavy_kernels")):
            ks = ", ".join(f"<code>{e(k)}</code> ×{n}" for k, n in sorted(q[key].items())) or "none"
            out.append(f"<tr><td>{kind}<td>{ks}</tr>")
        out.append("</table></div>")
    pv = c.get("provenance")
    if pv and pv.get("image_libraries"):
        out.append("<h2>Image libraries the model's process loads</h2><div class=card><table>"
                   "<tr><th>SONAME<th>Path on the target<th>Attribution</tr>")
        for il in pv["image_libraries"]:
            out.append(f"<tr><td><code>{e(il['soname'])}</code><td><code>{e(il['path'])}</code>"
                       f"<td>{e(il['package'] or il['match'])}</tr>")
        out.append("</table></div>")
    lp = c.get("license_policy")
    if lp and lp.get("packages"):
        flagged = {f["package"] for f in lp["flags"]}
        by = {}
        for p in lp["packages"]:
            by.setdefault(p["license"] or "(none)", []).append(p)
        out.append(f"<h2>Licenses (deny: {e(', '.join(lp['deny']) or 'nothing')})</h2><div class=card><table>"
                   "<tr><th>License (apk metadata)<th>Packages<th>Examples</tr>")
        for lic, ps in sorted(by.items(), key=lambda kv: (not any(p["package"] in flagged for p in kv[1]), -len(kv[1]))):
            hit = any(p["package"] in flagged for p in ps)
            names = ", ".join(f"<code>{e(p['package'])}</code>" for p in ps[:3]) + (f", … (+{len(ps) - 3})" if len(ps) > 3 else "")
            out.append(f"<tr><td>{e(lic)}{' <span class=\"pill bad\">flagged</span>' if hit else ''}"
                       f"<td class=num>{len(ps)}<td>{names}</tr>")
        out.append("</table></div><details><summary>Every package</summary><div class=card><table>"
                   "<tr><th>Package<th>License<th>Source</tr>")
        for p in lp["packages"]:
            out.append(f"<tr><td><code>{e(p['package'])}</code><td>{e(p['license'])}<td>{e(p['source'])}</tr>")
        out.append("</table></div></details>")
    fp = v.get("footprint")
    if fp:
        out.append(f"<footer>Footprint: {fp['bundle_libs']} bundled libraries from {fp['packages']} apks "
                   f"({fp['bytes'] / 1e6:.1f} MB); {fp['libs_loaded']} libraries loaded in total. "
                   f"One target image, one input set, one run: see docs/DESIGN.md for what a PASS establishes.</footer>")
    out.append("</main></html>")
    return "\n".join(out) + "\n"
