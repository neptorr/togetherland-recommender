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
        _, dlo, dhi = res["item_cf_minus_pop_ci"]
        self.assertLessEqual(dlo, dhi)

    def test_build_matrix_skips_invalid_players(self):
        import pandas as pd
        from recommender import build_implicit_matrix_from_live
        df = pd.DataFrame([
            {"player_hash": float("nan"), "event_type": "fish_caught", "realm": "Main"},
            {"player_hash": "", "event_type": "fish_caught", "realm": "Main"},
            {"player_hash": " server_1", "event_type": "music_play", "realm": "Main", "meta": {"source": "DJZone"}},
            {"player_hash": " p_abc ", "event_type": "fish_caught", "realm": "Main"},
        ])
        mat = build_implicit_matrix_from_live(df)
        self.assertEqual(list(mat.index), ["p_abc"])
        self.assertEqual(list(mat.columns), ["Fishing"])

    def test_eval_raises_on_zero_eligible_players(self):
        import pandas as pd
        empty = pd.DataFrame({"Fishing": [1.0]}, index=["p1"])
        with self.assertRaises(ValueError):
            evaluate_all_models(empty, k=3, n_repeats=2)


if __name__ == "__main__":
    unittest.main()
