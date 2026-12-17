"""`python -m bench report`: result summaries and pairwise parity."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from bench import cli
from bench.parity import attach_comparison_signature


def run_result(label, chunks, *, indices=(1, 2), seed=1234):
    result = {
        "label": label,
        "backend": "trt-split-smolvla",
        "status": "ok",
        "model": {"key": "smolvla-base", "family": "smolvla"},
        "obs": {"kind": "synthetic", "hw": [2, 2], "views": 1, "seed": seed},
        "meta": {"chunk_size": 2, "action_dim": 2,
                 "fixture_parity": {"status": "PASS", "cosine": 0.999999,
                                    "max_pct_range": 0.12}},
        "latency_ms": {"p50": 107.5, "p95": 108.4, "hz_mean": 9.3,
                       "drift_q4_vs_q1_pct": 0.9},
        "rss_after_load_mb": 1445.6,
        "saved_chunks": {
            "noise_injected": True,
            "obs_indices": list(indices),
            "seed": seed,
            "input_sha256": ["input-1", "input-2"],
            "noise_sha256": ["noise-1", "noise-2"],
            "chunks": chunks,
        },
    }
    return attach_comparison_signature(result)


def capture(func, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = func(*args)
    return code, out.getvalue(), err.getvalue()


class ReportTests(unittest.TestCase):
    def write(self, root: Path, name: str, result: dict) -> Path:
        path = root / name
        path.write_text(json.dumps(result, allow_nan=False))
        return path

    def test_table_lists_runs_and_compares_reference(self):
        chunks = np.full((2, 2, 2), 0.5, dtype=np.float32).tolist()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, "reference.json", run_result("reference", chunks))
            self.write(root, "candidate.json", run_result("candidate", chunks))
            code, out, _ = capture(cli.main,
                                   ["report", str(root), "--reference", "reference"])
        self.assertEqual(code, 0)
        self.assertIn("| label", out)
        self.assertIn("reference", out)
        self.assertIn("smolvla-base", out)
        self.assertIn("107.50", out)
        self.assertIn("parity vs reference:", out)
        self.assertIn("candidate: PASS", out)

    def test_json_output_and_non_result_files_skipped(self):
        chunks = np.zeros((2, 2, 2), dtype=np.float32).tolist()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, "run.json", run_result("smolvla.aot", chunks))
            self.write(root, "memory.json", {"first": 1, "last": 2})
            code, out, err = capture(cli.main, ["report", str(root), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(len(payload["runs"]), 1)
        self.assertEqual(payload["runs"][0]["label"], "smolvla.aot")
        self.assertEqual(payload["runs"][0]["fixture_parity"], "PASS")
        self.assertIsNone(payload["parity"])
        self.assertIn("skipped 1 JSON file", err)

    def test_missing_reference_is_an_error(self):
        chunks = np.zeros((2, 2, 2), dtype=np.float32).tolist()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(run_result("candidate", chunks)))
            code, out, err = capture(cli.main,
                                     ["report", str(path), "--reference", "missing"])
        self.assertEqual(code, 1)
        self.assertIn("| label", out)
        self.assertIn("error:", err)

    def test_missing_path_is_an_error(self):
        code, _, err = capture(cli.main, ["report", "/no/such/results"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
