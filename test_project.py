import unittest

import numpy as np

from inventory import build_fixture
from retrieve import BM25, build_indexes


class RetrievalTests(unittest.TestCase):
    def test_full_probe_matches_flat(self):
        vectors = np.random.default_rng(2).normal(size=(100, 6)).astype("float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        flat, ivf = build_indexes(vectors, nlist=2)
        ivf.nprobe = 2
        np.testing.assert_array_equal(flat.search(vectors[:4], 4)[1], ivf.search(vectors[:4], 4)[1])

    def test_held_out_queries_and_lexical_baseline(self):
        _, train, held = build_fixture()
        self.assertFalse(set(train).intersection(held))
        baseline = BM25(["lamp lamp canopy", "bicycle tire"])
        self.assertEqual(baseline.search("lamp", 2), [0])
        self.assertEqual(baseline.search("unknown", 2), [])
