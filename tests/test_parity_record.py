"""Parity is recorded, not enforced: the shared helpers the VLA backends and WAM probes use."""

import unittest

import numpy as np

from bench.backends.base import record_parity
from bench.parity import chunk_metrics, passes
from scripts.wam.probe import fixture_parity, ring_row


class ParityRecordTests(unittest.TestCase):
    def test_metrics_and_gate(self):
        ref = np.linspace(-1, 1, 70).reshape(10, 7)
        self.assertTrue(passes(chunk_metrics(ref, ref)))
        off = ref.copy()
        off[0, 0] += 0.05                                   # 2.5 % of the range of 2
        m = chunk_metrics(off, ref)
        self.assertAlmostEqual(m["max_pct_range"], 2.5)
        self.assertFalse(passes(m))

    def test_record_marks_fail_but_keeps_missing(self):
        report = {"status": "PASS"}
        record_parity(report, True, "fine")
        self.assertEqual(report["status"], "PASS")
        record_parity(report, False, "device chain off")
        self.assertEqual(report["status"], "FAIL")
        missing = {"status": "MISSING"}
        record_parity(missing, False, "no fixture")
        self.assertEqual(missing["status"], "MISSING")

    def test_one_layout_for_every_model(self):
        from bench.parity import fixture_report
        m = chunk_metrics(np.ones(4), np.ones(4))
        vla = fixture_report(m, "stock PyTorch float32", ok=False, input_ids_match=False, reports={})
        wam = fixture_parity(np.ones(4), np.ones(4), "FP32 stock")
        top = ["status", "cosine", "max_abs", "mean_abs", "max_pct_range", "threshold",
               "max_pct_range_threshold", "reference"]
        self.assertEqual(list(vla)[:8], top)
        self.assertEqual(list(wam), top)
        self.assertEqual((vla["status"], wam["status"]), ("FAIL", "PASS"))   # ok=False: ids differ

    def test_wam_fixture_and_ring(self):
        ref = np.random.default_rng(0).standard_normal((16, 7))
        self.assertEqual(fixture_parity(ref, ref, "same")["status"], "PASS")
        self.assertEqual(fixture_parity(ref + 0.1, ref, "off")["status"], "FAIL")
        with self.assertRaises(ValueError):
            fixture_parity(np.full_like(ref, np.nan), ref, "nan")
        row = ring_row(ref, ref, bf16=ref * 1.01)
        self.assertTrue(row["fp32_pass"])
        self.assertEqual(set(row), {"fp32_cosine", "fp32_max_abs", "fp32_max_pct_range", "fp32_pass",
                                    "bf16_cosine", "bf16_max_abs", "bf16_vs_fp32_cosine"})


if __name__ == "__main__":
    unittest.main()
