"""Unit tests for recommender caching, masking, and ranking metrics."""

import unittest
import numpy as np

from recommender import (
    evaluate_all_models,
    fit_item_cf,
    fit_svd,
    generate_synthetic_matrix,
    ndcg_at_k,
    score_item_cf,
    score_popular,
    score_svd,
)


class TestRecommender(unittest.TestCase):
    def setUp(self):
        self.mat = generate_synthetic_matrix(40)

    def test_ndcg_at_k(self):
        self.assertAlmostEqual(ndcg_at_k("A", ["A", "B", "C"], k=3), 1.0, places=5)
        self.assertAlmostEqual(ndcg_at_k("B", ["A", "B", "C"], k=3), 1.0 / np.log2(3), places=5)
        self.assertAlmostEqual(ndcg_at_k("D", ["A", "B", "C"], k=3), 0.0, places=5)

    def test_recommendations_exclude_seen_items(self):
        pid = self.mat.index[0]
        user_raw = self.mat.loc[pid]
        seen = set(user_raw[user_raw > 0].index)

        pop_counts = (self.mat > 0).sum(axis=0)
        sim = fit_item_cf(self.mat)
        recon = fit_svd(self.mat, n_factors=4)

        for recs in (
            score_popular(user_raw, pop_counts, top_k=3),
            score_item_cf(user_raw, sim, top_k=3),
            score_svd(pid, user_raw, recon, top_k=3),
        ):
            rec_items = {it for it, _ in recs}
            self.assertEqual(len(rec_items & seen), 0)

    def test_shared_eval_returns_all_models(self):
        res = evaluate_all_models(self.mat, k=3, n_repeats=2, seed=1)
        for name in ("popularity", "item_cf", "svd"):
            self.assertIn(name, res)
            self.assertTrue(0.0 <= res[name]["hr_mean"] <= 1.0)
            self.assertTrue(0.0 <= res[name]["ndcg_mean"] <= 1.0)
            lo, hi = res[name]["ci_95"]
            self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main()
