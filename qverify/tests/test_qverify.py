"""Unit tests for qverify's host-side logic, on synthetic fixtures (no target needed).

  python3 -m unittest discover -s qverify/tests -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import qverify as qv  # noqa: E402
from tensorspec import read_spec, write_spec  # noqa: E402

STAGE = "/tmp/qv/case"
REAL = "/data/var/tmp/qv/case"


class Spdx(unittest.TestCase):
    CASES = [("GPL-3.0-only LGPL-2.1-only", True), ("MIT OR GPL-3.0-only", False),
             ("GPL-3.0-only OR GPL-3.0-or-later", True), ("GPL-2.0-only WITH Classpath-exception-2.0", False),
             ("Apache-2.0 AND GPL-3.0-or-later", True), ("(MIT OR GPL-3.0-only) AND GPL-3.0-only", True),
             ("(MIT OR GPL-3.0-only) AND BSD-3-Clause", False), ("GPL-3.0-or-later WITH GCC-exception-3.1", True),
             ("Apache-2.0", False), ("gpl-3.0-only", True),
             ("GPL-3.0-only OR", True), ("(MIT", True), ("MIT AND", True), ("OR MIT", True), ("MIT )", True)]

    def test_expressions(self):
        for lic, want in self.CASES:
            with self.subTest(lic=lic):
                self.assertEqual(bool(qv.license_flags([{"package": "p", "license": lic}], ["GPL-3.0*"])), want)

    def test_unknown(self):
        pk = [{"package": "p", "license": ""}, {"package": "q", "license": "UNKNOWN"}]
        self.assertEqual(qv.license_flags(pk, ["GPL-3.0*"]), [])
        self.assertEqual([f["package"] for f in qv.license_flags(pk, ["GPL-3.0*"], deny_unknown=True)], ["p", "q"])


class PackageSymlinks(unittest.TestCase):
    def test_links_stay_inside_the_package(self):
        d = Path(tempfile.mkdtemp())
        lib = d / "usr/lib"
        lib.mkdir(parents=True)
        (lib / "libx.so.1.0").write_bytes(b"x")
        os.symlink("/usr/lib/libx.so.1.0", lib / "libx.so.1")
        os.symlink("/etc/passwd", lib / "liby.so.1")
        os.symlink("../../../../../../etc/hostname", lib / "libz.so.1")
        self.assertEqual(qv.real_in_package(lib / "libx.so.1", d), (lib / "libx.so.1.0").resolve())
        self.assertIsNone(qv.real_in_package(lib / "liby.so.1", d))
        self.assertIsNone(qv.real_in_package(lib / "libz.so.1", d))
        shutil.rmtree(d)


class TensorSpec(unittest.TestCase):
    def test_roundtrip_all_dtypes(self):
        d = Path(tempfile.mkdtemp())
        t = {"f": np.arange(6, dtype=np.float32).reshape(2, 3), "l": np.array([[1, -2]], np.int64),
             "i": np.array([7], np.int32), "u": np.array([255], np.uint8), "b": np.array([True, False]),
             "e": np.zeros((0, 4), np.float32), "s": np.float32(2.5), "z": np.array(7, np.int64)}
        write_spec(d, t)
        back = read_spec(d)
        for k, v in t.items():
            self.assertEqual(back[k].dtype, np.asarray(v).dtype)
            self.assertEqual(back[k].shape, np.shape(v))  # rank 0 stays rank 0
            np.testing.assert_array_equal(back[k], v)
        shutil.rmtree(d)


class Loader(unittest.TestCase):
    LOG = "\n".join([
        f"libs: object libonnxruntime.so.1 loaded; real soname: libonnxruntime.so.1 loaded from: {REAL}/lib/libonnxruntime.so.1.24.4",
        f"libs: sopen_elf_and_verify:2367:{STAGE}/lib/libc.so.6: open failed (No such file or directory)",
        "libs: libc.so.6: found; real path:/proc/boot/libc.so.6",
        "libs: object libc.so.6 loaded; real soname: libc.so.6 loaded from: /proc/boot/libc.so.6",
        "libs: sopen_elf_and_verify:2367:/system/lib/libre2.so.11: open failed (No such file or directory)",
        "ldd:FATAL: Could not load library libre2.so.11",
    ])

    def test_parse(self):
        loads, errors = qv.parse_loader(self.LOG)
        self.assertEqual(dict(loads)["libc.so.6"], "/proc/boot/libc.so.6")
        self.assertEqual(len(loads), 2)
        self.assertTrue(any("FATAL" in e for e in errors))


class Closure(unittest.TestCase):
    def test_image_first_then_store(self):
        graph = {"runner": ["libonnxruntime.so.1", "libc.so.6"], "ort": ["libre2.so.11", "libc++.so.1"],
                 "re2": ["libabsl_base.so.2508.0.0"], "absl": []}
        paths = {k: Path(f"/fake/{k}") for k in graph}
        store = {"libonnxruntime.so.1": (paths["ort"], {"name": "onnxruntime"}),
                 "libre2.so.11": (paths["re2"], {"name": "re2"}),
                 "libc++.so.1": (paths["absl"], {"name": "libc++"})}
        image = {"libc.so.6": "/proc/boot/libc.so.6", "libc++.so.1": "/usr/lib/libc++.so.1.0"}
        orig = qv.needed
        qv.needed = lambda p: graph[Path(p).name]
        try:
            bundle, from_image, missing = qv.resolve_closure([paths["runner"]], image, store)
        finally:
            qv.needed = orig
        self.assertEqual(sorted(bundle), ["libonnxruntime.so.1", "libre2.so.11"])
        self.assertEqual(sorted(from_image), ["libc++.so.1", "libc.so.6"])
        self.assertEqual(missing, ["libabsl_base.so.2508.0.0"])


def qdq_conv_model(path):
    w = numpy_helper.from_array(np.ones((2, 1, 3), np.int8), "w")
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"]),
        helper.make_node("DequantizeLinear", ["w", "s", "z"], ["wd"]),
        helper.make_node("Conv", ["xd", "wd"], ["y"]),
    ]
    inits = [w, numpy_helper.from_array(np.array(0.1, np.float32), "s"),
             numpy_helper.from_array(np.array(0, np.int8), "z")]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 6])], inits)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)


class Verify(unittest.TestCase):
    """verify() on a synthetic bundle: one bundled library, one image library, a QDQ Conv model."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.b, self.res, self.ref = self.d / "case", self.d / "case/results", self.d / "ref"
        (self.res / "out").mkdir(parents=True)
        qdq_conv_model(self.b / "model.onnx")
        out = {"y": np.linspace(0, 1, 12, dtype=np.float32).reshape(1, 2, 6), "k": np.array([3], np.int64)}
        write_spec(self.res / "out", out, stem="out")
        write_spec(self.ref, out, stem="out")
        self.manifest = {"libs": [{"soname": "libonnxruntime.so.1", "file": "libonnxruntime.so.1.24.4",
                                   "sha256": "a" * 64, "package": "onnxruntime-1.24.4-r0"}],
                         "packages": [{"name": "onnxruntime", "version": "1.24.4-r0", "license": "MIT"}],
                         "from_image": {"libc.so.6": "/proc/boot/libc.so.6"}, "image_candidates": {},
                         "store_index": {}, "preflight_missing": [], "omitted": [], "bytes": 1,
                         "license_policy": {"deny": ["GPL-3.0*"], "deny_unknown": False, "flags": []}}
        self.image = {"uname": "QNX test", "lib_dirs": qv.LIB_DIRS, "libs": {"libc.so.6": "/proc/boot/libc.so.6"},
                      "paths": ["/proc/boot/libc.so.6"]}
        self.log = [f"libs: object libonnxruntime.so.1 loaded; real soname: libonnxruntime.so.1 loaded from: "
                    f"{REAL}/lib/libonnxruntime.so.1.24.4",
                    "libs: object libc.so.6 loaded; real soname: libc.so.6 loaded from: /proc/boot/libc.so.6"]
        self.hashes = {f"{REAL}/lib/libonnxruntime.so.1.24.4": "a" * 64, "/proc/boot/libc.so.6": "c" * 64}
        self.profile = [{"cat": "Node", "name": "conv_kernel_time",
                         "args": {"op_name": "QLinearConv", "provider": "CPUExecutionProvider"}}]
        self.rc = 0
        self.owners = {}

    def tearDown(self):
        shutil.rmtree(self.d)

    def run_verify(self):
        (self.b / "manifest.json").write_text(json.dumps(self.manifest))
        (self.res / "rc.txt").write_text(f"{self.rc}\n")
        (self.res / "loader.log").write_text("\n".join(self.log) + "\n")
        (self.res / "guest.json").write_text(json.dumps({"staging_dir": STAGE, "real_dir": REAL,
                                                         "loaded_sha256": self.hashes, "apk_owners": self.owners}))
        for f in self.res.glob("prof*.json"):
            f.unlink()
        if self.profile is not None:
            (self.res / "prof_1.json").write_text(json.dumps(self.profile))
        return qv.verify(self.b, self.ref, self.image)

    def test_all_pass(self):
        v = self.run_verify()
        self.assertTrue(v["pass"], json.dumps(v["checks"], indent=1))

    def test_bundled_bytes_differ(self):
        self.hashes[f"{REAL}/lib/libonnxruntime.so.1.24.4"] = "b" * 64
        self.assertFalse(self.run_verify()["checks"]["provenance"]["pass"])

    def test_unprobed_image_path(self):
        self.log[1] = "libs: object libc.so.6 loaded; real soname: libc.so.6 loaded from: /tmp/evil/libc.so.6"
        self.assertFalse(self.run_verify()["checks"]["provenance"]["pass"])

    def test_missing_profile_fails_quantized_check(self):
        self.profile = None
        q = self.run_verify()["checks"]["quantized_execution"]
        self.assertFalse(q["pass"])
        self.assertIn("no kernel profile", q["reason"])

    def test_dequantized_float_execution(self):
        self.profile = [{"cat": "Node", "name": "c_kernel_time", "args": {"op_name": "Conv",
                                                                         "provider": "CPUExecutionProvider"}}]
        self.assertIn("no integer kernels", self.run_verify()["checks"]["quantized_execution"]["reason"])

    def test_partial_float_fallback(self):
        self.profile.append({"cat": "Node", "name": "c2_kernel_time",
                             "args": {"op_name": "Conv", "provider": "CPUExecutionProvider"}})
        q = self.run_verify()["checks"]["quantized_execution"]
        self.assertFalse(q["pass"])
        self.assertIn("float compute kernels ran", q["reason"])

    def test_integer_output_must_match_exactly(self):
        write_spec(self.res / "out", {"y": np.linspace(0, 1, 12, dtype=np.float32).reshape(1, 2, 6),
                                      "k": np.array([4], np.int64)}, stem="out")
        p = self.run_verify()["checks"]["parity"]
        self.assertFalse(p["pass"])
        self.assertEqual(p["mismatched_outputs"], ["k"])

    def test_image_library_without_digest_is_unverified(self):
        del self.hashes["/proc/boot/libc.so.6"]
        p = self.run_verify()["checks"]["provenance"]
        self.assertFalse(p["pass"])
        self.assertEqual(p["bytes_unverified"], ["libc.so.6"])

    def test_optional_miss_then_runtime_error_is_a_run_failure(self):
        self.rc = 1
        self.log += [f"libs: sopen_elf_and_verify:1:{STAGE}/lib/libextra.so.1: open failed (No such file or directory)",
                     "QV_ERROR: CreateSession: model is invalid"]
        v = self.run_verify()
        self.assertTrue(v["checks"]["loader"]["pass"])
        self.assertEqual(v["checks"]["loader"]["optional_not_found"], ["libextra.so.1"])
        self.assertFalse(v["checks"]["run"]["pass"])

    def test_repeated_kernel_events_count_once(self):
        # a loop or several runs repeat a node's events; the float budget counts distinct nodes
        self.manifest_model_unwrapped_float()
        self.profile += [{"cat": "Node", "name": "head_kernel_time",
                          "args": {"op_name": "Gemm", "provider": "CPUExecutionProvider"}}] * 3
        self.assertTrue(self.run_verify()["checks"]["quantized_execution"]["pass"])

    def manifest_model_unwrapped_float(self):
        m = onnx.load(self.b / "model.onnx")
        m.graph.initializer.append(numpy_helper.from_array(np.ones((2, 2), np.float32), "hw"))
        m.graph.node.append(helper.make_node("Gemm", ["hx", "hw"], ["hy"], name="head"))
        m.graph.input.append(helper.make_tensor_value_info("hx", TensorProto.FLOAT, [1, 2]))
        onnx.save(m, self.b / "model.onnx")

    def test_missing_library_named_with_package(self):
        self.rc = 1
        self.manifest["preflight_missing"] = [{"soname": "libre2.so.11", "supplied_by": "re2-2025.11.05-r0"}]
        self.log = Loader.LOG.splitlines()
        v = self.run_verify()
        self.assertFalse(v["checks"]["loader"]["pass"])
        self.assertEqual(v["checks"]["loader"]["missing"],
                         [{"soname": "libre2.so.11", "supplied_by": "re2-2025.11.05-r0"}])


class Round8Edges(Verify):
    """Edge cases from the Stage 2 (round 8) reviews."""

    def test_unnamed_nodes_are_not_collapsed(self):
        ev = {"cat": "Node", "name": "_kernel_time", "args": {"op_name": "Conv", "provider": "CPUExecutionProvider"}}
        self.profile = [{"cat": "Node", "name": "_kernel_time",
                         "args": {"op_name": "QLinearConv", "provider": "CPUExecutionProvider"}}, ev, dict(ev)]
        q = self.run_verify()["checks"]["quantized_execution"]
        self.assertFalse(q["pass"])  # a float Conv ran beside the integer one; the QDQ model allows none
        self.assertEqual(q["float_heavy_kernels"], {"Conv": 2})

    def test_qdq_seen_through_transpose(self):
        m = onnx.load(self.b / "model.onnx")
        conv = next(n for n in m.graph.node if n.op_type == "Conv")
        m.graph.node.insert(list(m.graph.node).index(conv), helper.make_node("Transpose", ["xd"], ["xt"], perm=[0, 1, 2]))
        conv.input[0] = "xt"
        onnx.save(m, self.b / "model.onnx")
        self.assertEqual(qv.model_quant_info(self.b / "model.onnx")[1], 0)  # still QDQ-wrapped: no float allowance

    def test_prefused_integer_op_counts_as_declared(self):
        g = helper.make_graph([helper.make_node("DynamicQuantizeMatMul", ["a", "b", "s"], ["y"], domain="com.microsoft")],
                              "g", [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])])
        onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]),
                  self.d / "fused.onnx")
        self.assertEqual(qv.model_quant_info(self.d / "fused.onnx")[0], ["DynamicQuantizeMatMul"])

    def test_non_cpu_provider_fails(self):
        self.profile[0]["args"]["provider"] = "SomeAcceleratorExecutionProvider"
        self.assertIn("unexpected providers", self.run_verify()["checks"]["quantized_execution"]["reason"])

    def test_unresolved_symbol_is_a_loader_failure(self):
        self.rc = 1
        self.log.append("libs: libfoo.so.1: unresolved symbol bar_v2: cannot load")
        self.assertFalse(self.run_verify()["checks"]["loader"]["pass"])

    def test_signal_death_is_a_run_failure_not_a_missing_library(self):
        self.rc = 139
        self.log.append(f"libs: sopen_elf_and_verify:1:{STAGE}/lib/libopt.so.1: open failed (No such file or directory)")
        v = self.run_verify()
        self.assertTrue(v["checks"]["loader"]["pass"])
        self.assertIn("terminated by signal 11", v["checks"]["run"]["errors"])

    def test_nonfinite_diff_is_valid_json(self):
        write_spec(self.res / "out", {"y": np.full((1, 2, 6), np.nan, np.float32), "k": np.array([3], np.int64)},
                   stem="out")
        v = self.run_verify()
        self.assertEqual(v["checks"]["parity"]["mismatched_outputs"], ["y"])
        json.dumps(v, allow_nan=False)  # raises on NaN/Infinity

    def test_advisories_do_not_appear_as_fixes_on_pass(self):
        self.manifest["store_index"] = {"libc.so.6": {"package": "libc-x", "license": "BSD", "sha256": "d" * 64}}
        v = self.run_verify()
        self.assertTrue(v["pass"])
        report = qv.render_report(v, self.manifest, self.image)
        self.assertIn("Advisories", report)
        self.assertNotIn("Fix hints", report)

    def test_case_names(self):
        for bad in ("..", ".", "../x", "a b", "-x"):
            with self.assertRaises(ValueError):
                qv.run_bundle(self.b, "10.0.0.1", bad, "all")


class ApkOwners(Verify):
    """Image libraries attributed through the target's own apk database."""

    def setUp(self):
        super().setUp()
        self.owners = {"/proc/boot/libc.so.6": "libc-1.0-r1"}

    def test_owner_and_revision_difference(self):
        self.manifest["store_index"] = {"libc.so.6": {"package": "libc-1.0-r2", "license": "BSD", "sha256": "e" * 64}}
        v = self.run_verify()
        il = v["checks"]["provenance"]["image_libraries"][0]
        self.assertEqual((il["package"], il["match"], il["store_candidate"]), ("libc-1.0-r1", "target apk database", "libc-1.0-r2"))
        self.assertIn("target apk database", qv.render_report(v, self.manifest, self.image))


class Outputs(ApkOwners):
    """The console summary and the HTML report are renderings of the same verdict."""

    def verdict(self):
        self.manifest["store_index"] = {"libc.so.6": {"package": "libc-1.0-r2", "license": "BSD", "sha256": "e" * 64}}
        v = self.run_verify()
        v["model"], v["opt"] = "dir/m<1>.onnx", "all"
        return v

    def test_console_summary(self):
        v = self.verdict()
        text = qv.console_summary(v, self.manifest, self.image, "out/report.md", color=False)
        self.assertIn("VERDICT: PASS", text)
        self.assertIn("PASS  provenance", text)
        self.assertIn("1 advisory (not failing)", text)
        self.assertNotIn("\033", text)
        self.assertIn("\033[1;32mPASS", qv.console_summary(v, self.manifest, self.image, "r", color=True))

    def test_console_summary_lists_fixes_on_failure(self):
        self.profile[:] = [e for e in self.profile if e["args"].get("op_name") not in qv.INT_KERNELS]
        v = self.verdict()
        text = qv.console_summary(v, self.manifest, self.image, "r", color=False)
        self.assertIn("VERDICT: FAIL", text)
        self.assertIn("Fix:", text)

    def test_html_report_escapes_and_is_self_contained(self):
        v = self.verdict()
        rows = qv.render_report(v, self.manifest, self.image, rows_only=True)
        page = qv.render_html(v, rows, *qv.fix_hints(v, self.manifest), self.image)
        self.assertIn("m&lt;1&gt;.onnx", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("http", page)
        self.assertEqual(len(rows), len(v["checks"]))

    def test_one_advisory_per_package_pair(self):
        v = self.verdict()
        il = dict(v["checks"]["provenance"]["image_libraries"][0], soname="libc2.so.6")
        v["checks"]["provenance"]["image_libraries"].append(il)
        _, adv = qv.fix_hints(v, self.manifest)
        self.assertEqual(sum("target apk database" in a for a in adv), 1)
        self.assertIn("`libc.so.6`, `libc2.so.6` belong to", " ".join(adv))


class ReviewRound10(Verify):
    """Findings from the review of the public tree (Dec 8)."""

    def test_named_quantized_node_running_as_float_fails_even_within_the_budget(self):
        # One legitimately-float Gemm raises the budget to 1; the QDQ-wrapped Conv then runs as
        # float under its own name. Totals alone (1 float kernel <= budget 1) would pass.
        self.manifest_model_unwrapped_float()
        m = onnx.load(self.b / "model.onnx")
        conv = next(n for n in m.graph.node if n.op_type == "Conv")
        conv.name = "conv1"
        onnx.save(m, self.b / "model.onnx")
        self.profile.append({"cat": "Node", "name": "conv1_kernel_time",
                             "args": {"op_name": "Conv", "provider": "CPUExecutionProvider"}})
        q = self.run_verify()["checks"]["quantized_execution"]
        self.assertFalse(q["pass"])
        self.assertEqual(q["fell_back_nodes"], ["conv1"])
        self.assertIn("ran as float", q["reason"])

    def test_standalone_verify_exit_code(self):
        from types import SimpleNamespace
        image = self.d / "image.json"
        image.write_text(json.dumps(self.image))
        args = SimpleNamespace(bundle=str(self.b), ref=str(self.ref), image=str(image))
        self.run_verify()  # writes the fixture files
        with self.assertRaises(SystemExit) as ok:
            qv.cmd_verify(args)
        self.assertEqual(ok.exception.code, 0)
        (self.res / "rc.txt").write_text("1\n")
        with self.assertRaises(SystemExit) as bad:
            qv.cmd_verify(args)
        self.assertEqual(bad.exception.code, 1)

    def test_external_data_is_rejected(self):
        m = onnx.load(self.b / "model.onnx")
        onnx.save(m, self.d / "ext.onnx", save_as_external_data=True, location="ext.bin", size_threshold=0)
        with self.assertRaises(ValueError):
            qv.reject_external_data(self.d / "ext.onnx")
        qv.reject_external_data(self.b / "model.onnx")


class StorePins(unittest.TestCase):
    def test_every_pinned_line_is_a_sha256_and_an_apk(self):
        import setup_store
        pins = setup_store.load_pins()
        self.assertGreaterEqual(len(pins), 90)
        self.assertTrue(all(k.endswith(".apk") and len(v) == 64 for k, v in pins.items()))
        self.assertEqual(setup_store.package_for("libabsl_raw_hash_set.so.2508.0.0"), "abseil-cpp-raw-hash-set")


class SpdxRound8(unittest.TestCase):
    def test_lowercase_operators_and_no_policy(self):
        self.assertEqual(qv.license_flags([{"package": "p", "license": "mit or gpl-3.0-only"}], ["GPL-3.0*"]), [])
        self.assertEqual(qv.license_flags([{"package": "p", "license": "GPL-3.0-only OR"}], []), [])


class RandomInputs(unittest.TestCase):
    def test_signature(self):
        d = Path(tempfile.mkdtemp())
        g = helper.make_graph([helper.make_node("Identity", ["ids"], ["o"])], "g",
                              [helper.make_tensor_value_info("ids", TensorProto.INT64, ["n", 32]),
                               helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                              [helper.make_tensor_value_info("o", TensorProto.INT64, ["n", 32])])
        onnx.save(helper.make_model(g), d / "m.onnx")
        qv.random_inputs(d / "m.onnx", 0, d / "in", int_high=1000)
        t = read_spec(d / "in")
        self.assertEqual((t["ids"].dtype, t["ids"].shape), (np.dtype("int64"), (1, 32)))
        self.assertTrue(((t["ids"] >= 0) & (t["ids"] < 1000)).all())
        self.assertEqual(t["x"].dtype, np.dtype("float32"))
        shutil.rmtree(d)

    def test_fixed_zero_dims_and_u8_bounds(self):
        d = Path(tempfile.mkdtemp())
        g = helper.make_graph([helper.make_node("Identity", ["b"], ["o"])], "g",
                              [helper.make_tensor_value_info("b", TensorProto.UINT8, ["n", 64]),
                               helper.make_tensor_value_info("e", TensorProto.FLOAT, [0, 3])],
                              [helper.make_tensor_value_info("o", TensorProto.UINT8, ["n", 64])])
        onnx.save(helper.make_model(g), d / "m.onnx")
        qv.random_inputs(d / "m.onnx", 0, d / "in", int_high=100000)
        t = read_spec(d / "in")
        self.assertEqual(t["e"].shape, (0, 3))
        self.assertTrue(t["b"].max() <= 255 and t["b"].max() > 100)  # drawn from the full u8 range, no wrap
        shutil.rmtree(d)

    def test_unsupported_type_is_an_error(self):
        d = Path(tempfile.mkdtemp())
        g = helper.make_graph([helper.make_node("Identity", ["h"], ["o"])], "g",
                              [helper.make_tensor_value_info("h", TensorProto.FLOAT16, [1])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT16, [1])])
        onnx.save(helper.make_model(g), d / "m.onnx")
        with self.assertRaises(ValueError):
            qv.random_inputs(d / "m.onnx", 0, d / "in")
        shutil.rmtree(d)


class CheckCli(unittest.TestCase):
    """cmd_check's exit codes and housekeeping, with the target side stubbed out."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.out = self.d / "out"
        self.out.mkdir()
        (self.out / "report.md").write_text("stale PASS\n")
        write_spec(self.d / "in", {"x": np.zeros((1, 3), np.float32)}, stem="in")
        self.calls, self.saved = [], {}
        stubs = {"host_reference": lambda *a: {"onnxruntime": "1.24.4"}, "reject_external_data": lambda m: None,
                 "probe_image": lambda ip: {"uname": "QNX test"}}
        for k, f in stubs.items():
            self.saved[k] = getattr(qv, k)
            setattr(qv, k, f)
        self.vm = {k: getattr(qv.qnxvm, k) for k in ("start", "wait_ssh", "stop")}
        qv.qnxvm.start = lambda *a, **k: self.calls.append("start")
        qv.qnxvm.wait_ssh = lambda slot: ("10.0.0.2", 1.0)
        qv.qnxvm.stop = lambda slot: self.calls.append("stop")
        self.saved["check_on_guest"] = qv.check_on_guest

    def tearDown(self):
        for k, f in self.saved.items():
            setattr(qv, k, f)
        for k, f in self.vm.items():
            setattr(qv.qnxvm, k, f)
        shutil.rmtree(self.d)

    def args(self, **kw):
        from types import SimpleNamespace
        a = dict(out=str(self.out), inputs=str(self.d / "in"), random_inputs=None, int_high=100, model="m.onnx",
                 opt="all", ref_python="py", ip=None, slot="9", omit=None, deny=[], deny_unknown=False,
                 require_quantized=False, name=None, runner="qv_run", store=[], index="idx")
        a.update(kw)
        return SimpleNamespace(**a)

    def fake_check(self, passed):
        def f(ip, image, model, inputs, ref, out, case, **kw):
            out.mkdir(parents=True, exist_ok=True)
            v = {"pass": passed, "checks": {}, "model": model}
            (out / "verdict.json").write_text(json.dumps(v))
            return v, {}
        return f

    def exit_code(self, a):
        with self.assertRaises(SystemExit) as cm:
            qv.cmd_check(a)
        return cm.exception.code

    def test_pass_and_fail(self):
        for passed, code in ((True, 0), (False, 1)):
            qv.check_on_guest = self.fake_check(passed)
            self.assertEqual(self.exit_code(self.args()), code)
            self.assertNotIn("stale", (self.out / "report.md").read_text())
            self.assertEqual(self.calls[-1], "stop")

    def test_error_writes_fresh_verdict_and_exit_2(self):
        def boom(*a, **k):
            raise RuntimeError("bundle failed")
        qv.check_on_guest = boom
        self.assertEqual(self.exit_code(self.args()), 2)
        self.assertIn("ERROR", (self.out / "report.md").read_text())
        self.assertIn("bundle failed", json.loads((self.out / "verdict.json").read_text())["error"])
        self.assertEqual(self.calls, ["start", "stop"])

    def test_boot_failure_still_tears_down(self):
        def no_ssh(slot):
            raise TimeoutError("no SSH")
        qv.qnxvm.wait_ssh = no_ssh
        self.assertEqual(self.exit_code(self.args()), 2)
        self.assertEqual(self.calls, ["start", "stop"])

    def test_reused_guest_is_not_stopped(self):
        qv.check_on_guest = self.fake_check(True)
        self.assertEqual(self.exit_code(self.args(ip="10.0.0.9")), 0)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
