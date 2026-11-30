import unittest

import numpy as np
import torch

from gcn_baseline.arxiv import operators, reference


class ArxivTests(unittest.TestCase):
    def test_both_orders_match_explicit_neighbor_means(self):
        # A two-neighbor center, two leaves and an isolated vertex.
        x = np.array([[1, 2], [3, 1], [1, 0], [2, 2]], dtype=np.float32)
        data = dict(x=x, ptr=np.array([0, 2, 3, 4, 4], np.int32),
                    index=np.array([1, 2, 0, 0], np.int32))
        eye = np.eye(2, dtype=np.float32)
        bias = np.array([-2, 1], dtype=np.float32)
        weights = {"root0.weight": eye, "neigh0.weight": 2 * eye, "neigh0.bias": bias,
                   "root1.weight": -eye, "neigh1.weight": eye, "neigh1.bias": -bias}

        def mean(rows):
            return np.stack([(rows[1] + rows[2]) / 2, rows[0], rows[0], np.zeros_like(rows[0])])

        hidden = np.maximum(x + 2 * mean(x) + bias, 0)
        logits = -hidden + mean(hidden) - bias
        ref_h, ref_z = reference(data, weights)
        np.testing.assert_array_equal(ref_h, hidden)
        np.testing.assert_array_equal(ref_z, logits)
        with torch.inference_mode():
            for variant, (first, second) in operators(data, weights, "cpu").items():
                with self.subTest(variant=variant):
                    h = first()
                    np.testing.assert_array_equal(h.numpy(), hidden)
                    np.testing.assert_array_equal(second(h).numpy(), logits)
