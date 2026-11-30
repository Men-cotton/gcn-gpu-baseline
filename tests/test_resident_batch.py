import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gcn_baseline.contract import reference
from gcn_baseline.resident_batch import audit_rows, expected_logits, prepare_window, result_keys
from test_baseline import fixture


class ResidentResults(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.manifest, self.arrays = fixture(Path(temp) / "bundle")
        self.ids = [2, 0, 1]
        self.keys = result_keys(self.ids, 4)
        self.logits = np.stack([expected_logits(self.arrays, r) for r in self.ids]).astype(np.float32)

    def test_key_width_and_ranges(self):
        keys = result_keys([2**20 - 1], 2708)
        self.assertEqual(keys.dtype, np.uint32)
        self.assertEqual(int(keys[0, -1]), ((2**20 - 1) << 12) | 2707)
        promoted = result_keys([2**20], 2708)
        self.assertEqual(promoted.dtype, np.uint64)
        self.assertEqual(int(promoted[0, -1]), (2**20 << 12) | 2707)
        for ids in ([1, 1], [-1], [2**32], []):
            with self.assertRaises(ValueError):
                result_keys(ids, 4)

    def test_order_and_integrity(self):
        mix = np.random.default_rng(99).permutation(12)
        keys = self.keys.ravel()[mix]
        logits = self.logits.reshape(12, 2)[mix]
        self.assertTrue(audit_rows(self.arrays, self.manifest, self.ids, keys, logits)["passed"])
        bad_key = keys.copy()
        bad_key[0] = bad_key[1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_rows(self.arrays, self.manifest, self.ids, bad_key, logits)
        with self.assertRaisesRegex(ValueError, "count"):
            audit_rows(self.arrays, self.manifest, self.ids, keys[:-1], logits[:-1])
        for wrong in (np.roll(self.logits, 1, axis=0), np.full_like(self.logits, np.nan)):
            with self.assertRaisesRegex(ValueError, "request .*vertex"):
                audit_rows(self.arrays, self.manifest, self.ids, self.keys, wrong)

    def test_default_and_varied_fp64_reference(self):
        np.testing.assert_allclose(self.logits[1], self.arrays["ref_logits"], atol=1e-6)
        x = self.arrays["x"].copy()
        # Request 1 doubles feature zero in this five-column fixture.
        x[:, 0] *= 2
        independent = reference({**self.arrays, "x": x})["logits"]
        np.testing.assert_allclose(expected_logits(self.arrays, 1), independent, atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_prequeued_batches_keep_all_outputs_including_partial_batch(self):
        import torch
        window = prepare_window(torch, self.arrays, self.manifest, torch.device("cpu"), self.ids, 2)
        window.warmup(2)
        self.assertTrue(torch.isnan(window.outputs).all())
        window.dispatch()
        with self.assertRaisesRegex(RuntimeError, "completed"):
            window.collect()
        self.assertIsNone(window.synchronize())
        keys, actual, report = window.collect()
        np.testing.assert_array_equal(keys, self.keys)
        np.testing.assert_allclose(actual, self.logits, atol=2e-5)
        self.assertEqual(report["requests"], 3)
        with self.assertRaisesRegex(RuntimeError, "once"):
            window.dispatch()


if __name__ == "__main__":
    unittest.main()
