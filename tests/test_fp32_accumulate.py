"""fp32_accumulate: FP16 MatMuls and constant-weight Gemms get the FP32-accumulate pattern."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator
except ImportError:                      # the board's runtime venv has no onnx
    onnx = None


@unittest.skipIf(onnx is None, "onnx not installed")
class Accumulate(unittest.TestCase):
    def test_matmul_and_gemm(self):
        from vla_common.fp32_accumulate import convert

        rng = np.random.default_rng(0)
        w = numpy_helper.from_array(rng.standard_normal((4, 4)).astype(np.float16), "w")
        g = numpy_helper.from_array(rng.standard_normal((3, 4)).astype(np.float16), "g")
        b = numpy_helper.from_array(rng.standard_normal(3).astype(np.float16), "b")
        nodes = [
            helper.make_node("MatMul", ["x", "w"], ["m"], name="mm"),
            helper.make_node("Gemm", ["m", "g", "b"], ["y"], name="gemm", transB=1),
        ]
        model = helper.make_model(helper.make_graph(
            nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [2, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2, 3])], [w, g, b]))
        x = rng.standard_normal((2, 4)).astype(np.float16)
        before = ReferenceEvaluator(model).run(None, {"x": x})[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.onnx"
            onnx.save(model, str(path))
            self.assertEqual(convert(path, None), 2)
            out = onnx.load(str(path))
        ops = [n.op_type for n in out.graph.node]
        self.assertNotIn("Gemm", ops)
        self.assertEqual(ops.count("MatMul"), 2)
        self.assertEqual(ops.count("Cast"), 6)  # 2 inputs and 1 output per MatMul
        after = ReferenceEvaluator(out).run(None, {"x": x})[0]
        np.testing.assert_allclose(after.astype(np.float32), before.astype(np.float32), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
