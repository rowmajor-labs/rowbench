"""CPU-only metadata tests for RowBench (no GPU required)."""
from __future__ import annotations

import math
import unittest

from bench.spec import TASKS, shape_label


class SpecTests(unittest.TestCase):
    def test_all_tasks_have_shapes_and_models(self):
        expected = {"rmsnorm", "rope", "swiglu", "softmax", "decode_attention", "int8_gemv"}
        self.assertEqual(set(TASKS), expected)
        total_shapes = 0
        for name, task in TASKS.items():
            self.assertGreaterEqual(len(task.shapes), 4, name)
            total_shapes += len(task.shapes)
            self.assertGreater(task.atol, 0)
            self.assertGreater(task.rtol, 0)
            self.assertTrue(task.baseline_label)
            for shape in task.shapes:
                b = task.bytes_moved(shape)
                self.assertIsInstance(b, int)
                self.assertGreater(b, 0)
                label = shape_label(task, shape)
                self.assertIn("=", label)
        self.assertEqual(total_shapes, 28)

    def test_reference_math_on_cpu(self):
        import torch
        t = TASKS["rmsnorm"]
        x, w = t.make_inputs(t.shapes[0], torch.device("cpu"))
        x = x[:4]
        y = t.reference(x, w)
        self.assertEqual(tuple(y.shape), (4, x.shape[1]))
        self.assertTrue(torch.isfinite(y).all())
        self.assertAlmostEqual(float(y.pow(2).mean()), 1.0, delta=0.5)

    def test_swiglu_reference(self):
        import torch
        t = TASKS["swiglu"]
        g = torch.tensor([[0.0, 1.0]], dtype=torch.float16)
        u = torch.tensor([[2.0, 1.0]], dtype=torch.float16)
        y = t.reference(g, u)
        self.assertAlmostEqual(float(y[0, 0]), 0.0, places=5)
        # SiLU(1) = 1 / (1 + e^-1) = 0.7310586
        self.assertAlmostEqual(float(y[0, 1]), 0.7310586, places=3)


if __name__ == "__main__":
    unittest.main()
