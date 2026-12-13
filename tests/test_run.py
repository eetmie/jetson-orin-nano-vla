"""./run.sh: model detection, bundle checks and the stage plan."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bench import run


def write_bundle(root: Path, meta_name: str, meta: dict, files: dict[str, bytes]) -> None:
    (root / meta_name).write_text(json.dumps(meta))
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    names = [meta_name, *files]
    (root / "MANIFEST.sha256").write_text("".join(
        f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n" for n in names))


XVLA = {"action_mode": "ee6d", "fixture": {"file": "fixture.npz"}, "graphs": []}


class DetectTests(unittest.TestCase):
    def test_each_bundle_kind(self):
        cases = {"smolvla-base": ("export_info.json", {}),
                 "pi05-libero": ("bundle.json", {"policy": "pi05_libero"}),
                 "pi05-base": ("bundle.json", {"policy": "pi05_lerobot"}),
                 "evo1-libero": ("bundle.json", {"model": "evo1"}),
                 "groot-n17-base": ("bundle.json", {"embodiment": "x", "deepstack": 3}),
                 "groot-n16-base": ("bundle.json", {"embodiment": "x"}),
                 "xvla-base": ("bundle.json", XVLA)}
        for model, (name, meta) in cases.items():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / name).write_text(json.dumps(meta))
                self.assertEqual(run.detect_model(Path(d)), model)

    def test_unknown_bundle_asks_for_model(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "bundle.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "--model"):
                run.detect_model(Path(d))


class ValidateTests(unittest.TestCase):
    def test_complete_bundle_passes(self):
        with tempfile.TemporaryDirectory() as d:
            write_bundle(Path(d), "bundle.json", XVLA, {"fixture.npz": b"x", "g/a.onnx": b"y"})
            self.assertEqual(run.validate_bundle("xvla-base", Path(d), True)["action_mode"], "ee6d")

    def test_changed_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            write_bundle(Path(d), "bundle.json", XVLA, {"fixture.npz": b"x"})
            (Path(d) / "fixture.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                run.validate_bundle("xvla-base", Path(d), True)

    def test_unlisted_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            write_bundle(Path(d), "bundle.json", XVLA, {"fixture.npz": b"x"})
            (Path(d) / "stray.onnx").write_bytes(b"z")
            with self.assertRaisesRegex(ValueError, "not in the bundle manifest"):
                run.validate_bundle("xvla-base", Path(d), True)

    def test_smolvla_aot_needs_hoisted_two_camera_export(self):
        with tempfile.TemporaryDirectory() as d:
            meta = {"fixture": {"file": "f.npz"}, "embed_tokens": "e.npy", "n_cam_slots": 1,
                    "kv": {"cross": "expert-projected"}}
            write_bundle(Path(d), "export_info.json", meta, {"f.npz": b"x", "e.npy": b"y"})
            with self.assertRaisesRegex(ValueError, "--baseline"):
                run.validate_bundle("smolvla-base", Path(d), True)
            run.validate_bundle("smolvla-base", Path(d), False)


class PlanTests(unittest.TestCase):
    def plan(self, model, optimized=True):
        cache = Path("/c")
        return run.plan(model, Path("/b"), cache, optimized, 300, cache / "out.json")

    def test_aot_stages_chain_their_caches(self):
        stages, bench = self.plan("xvla-base")
        self.assertEqual([s[0] for s in stages],
                         ["TensorRT engines", "AOT Triton denoise", "AOT Triton vision"])
        self.assertIn("/c/baseline-cache", stages[1][2])
        self.assertIn("/c/denoise-cache", stages[2][2])
        self.assertEqual(stages[2][1], Path("/c/optimized-cache"))
        self.assertIn("bench/aot/xvla/run_candidate.py", bench)
        self.assertEqual(bench[bench.index("--cache-dir") + 1], "/c/optimized-cache")

    def test_baseline_and_native_only_skip_aot(self):
        for model, optimized in (("xvla-base", False), ("pi05-base", True)):
            stages, bench = self.plan(model, optimized)
            self.assertEqual(len(stages), 1)
            self.assertEqual(bench[bench.index("--cache-dir") + 1], "/c/baseline-cache")


    def test_wam_builds_then_benchmarks_its_module(self):
        stages, bench = self.plan("far-libero", optimized=False)
        self.assertEqual(stages, [("TensorRT engines", Path("/c/engines"),
                                   [run.sys.executable, "-m", "scripts.wam.far.benchmark", "/b",
                                    "--engines", "/c/engines", "--build-only"])])
        self.assertEqual(bench[1:4], ["-m", "scripts.wam.far.benchmark", "/b"])
        self.assertEqual(bench[bench.index("--out") + 1], "/c/out.json")


class WamBundleTests(unittest.TestCase):
    def test_sealed_bundle_is_detected_and_valid(self):
        from scripts.wam.seal import seal
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "enc0.onnx").write_bytes(b"x")
            seal(Path(d), "far-libero")
            self.assertEqual(run.detect_model(Path(d)), "far-libero")
            self.assertEqual(run.validate_bundle("far-libero", Path(d), False), {"model": "far-libero"})
            (Path(d) / "enc0.engine").write_bytes(b"stale")      # nothing may be added after sealing
            with self.assertRaisesRegex(ValueError, "not in the bundle manifest"):
                run.validate_bundle("far-libero", Path(d), False)
            with self.assertRaisesRegex(ValueError, "names far-libero"):
                run.validate_bundle("lewam-robotwin", Path(d), False)


class CacheKeyTests(unittest.TestCase):
    def rel(self, model):
        return {p.relative_to(run.ROOT).as_posix() for p in run.build_sources(model)}

    def test_key_covers_the_build_code_only(self):
        groot = self.rel("groot-n16-base")
        for need in ("bench/vendor/trt_runtime.py", "bench/vendor/trt_ops.py", "bench/vendor/groot_trt.py",
                     "bench/aot/groot/build.py", "bench/aot/groot/kernels.py", "uv.lock"):
            self.assertIn(need, groot)
        for runtime_only in ("bench/runner.py", "bench/cli.py", "bench/vendor/pi05_trt.py",
                             "bench/vendor/vla_device.py", "bench/backends/trt_split_groot.py"):
            self.assertNotIn(runtime_only, groot)

    def test_imports_are_followed_into_functions_and_siblings(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.py").write_text("def f():\n    import b\n")
            (Path(d) / "b.py").write_text("from bench.vendor import trt_runtime\n")
            self.assertEqual({p.name for p in run.imported([Path(d) / "a.py"])},
                             {"a.py", "b.py", "__init__.py", "trt_runtime.py"})


class SummaryTests(unittest.TestCase):
    def test_parity_fail_is_reported_and_returns_false(self):
        from bench.parity import fixture_report
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.json"
            fp = fixture_report({"cosine": 0.99, "max_abs": 1, "mean_abs": 0.1, "max_pct_range": 3}, "stock")
            out.write_text(json.dumps({"label": "x", "status": "ok", "meta": {"fixture_parity": fp}}))
            self.assertFalse(run.summarize(out))
            fp = fixture_report({"cosine": 1.0, "max_abs": 0, "mean_abs": 0, "max_pct_range": 0}, "stock")
            out.write_text(json.dumps({"label": "x", "status": "ok", "meta": {"fixture_parity": fp}}))
            self.assertTrue(run.summarize(out))


class PowerMaskTests(unittest.TestCase):
    def test_reports_masks_the_boot_did_not_apply(self):
        conf = ("< POWER_MODEL ID=1 NAME=25W >\nTPC_POWER_GATING TPC_PG_MASK 1\n"
                "< POWER_MODEL ID=2 NAME=MAXN_SUPER >\nFBP_POWER_GATING FBP_PG_MASK 2\n"
                "TPC_POWER_GATING TPC_PG_MASK 240\n< PM_CONFIG DEFAULT=1 >\n")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "conf").write_text(conf)
            (Path(d) / "tpc_pg_mask").write_text("0\n")
            (Path(d) / "fbp_pg_mask").write_text("2\n")
            self.assertEqual(run.unapplied_masks(Path(d) / "conf", Path(d)), ["tpc_pg_mask 0, want 240"])
            (Path(d) / "tpc_pg_mask").write_text("240\n")
            self.assertEqual(run.unapplied_masks(Path(d) / "conf", Path(d)), [])


if __name__ == "__main__":
    unittest.main()
