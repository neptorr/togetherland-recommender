"""
Implicit-feedback recommendation system for Togetherland.

Builds a player x item interaction matrix from telemetry events (dwell time,
fish catches, shooter matches, storyline steps, music plays), compares
Popularity, Item-Item Collaborative Filtering (cosine similarity), and
TruncatedSVD using a shared leave-one-out protocol (HitRate@3, NDCG@3,
repeated splits, and player-level bootstrap 95% CI), and exports
item_similarity_matrix.csv.

Uses live data from data/events.jsonl when >= 10 players are present; otherwise
falls back to a synthetic 180-player demo matching the same schema.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent / "data"
LIVE_FILE = DATA_DIR / "events.jsonl"

ITEMS = [
    "Sakura",
    "CozyIsland",
    "RacingIsland",
    "ShooterIsland",
    "Fishing",
    "Storyline",
    "DJZone",
    "Guitar_English",
    "Guitar_Hindi",
    "Guitar_Global",
    "PavilionPiano",
]


def build_implicit_matrix_from_live(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw Togetherland telemetry_events into a player x item strength matrix."""
    scores = {}

    def add(player: str, item: str, weight: float):
        if item not in ITEMS or not isinstance(player, str):
            return
        pid = player.strip()
        if not pid or pid.startswith("server_"):
            return
        scores.setdefault(pid, {})
        scores[pid][item] = scores[pid].get(item, 0.0) + weight

    if df.empty:
        return pd.DataFrame(columns=[])

    for _, row in df.iterrows():
        p = row.get("player_hash")
        et = row.get("event_type")
        realm = row.get("realm")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}

        if et == "pos_sample" and realm in ITEMS:
            add(p, realm, 0.25)
        elif et == "realm_change" and realm in ITEMS:
            add(p, realm, 1.5)
        elif et == "fish_caught":
            add(p, "Fishing", 2.0)
        elif et == "shooter_match_start":
            add(p, "ShooterIsland", 3.0)
        elif et == "story_step" and (row.get("story_step") or 0) > 1:
            add(p, "Storyline", 2.5)
        elif et == "music_play":
            src = meta.get("source")
            pl = meta.get("playlist")
            if src == "Guitar":
                if pl in ("English", "C.English"):
                    add(p, "Guitar_English", 2.0)
                elif pl in ("Hindi", "C.Hindi"):
                    add(p, "Guitar_Hindi", 2.0)
                elif pl == "Global":
                    add(p, "Guitar_Global", 2.0)
            elif src == "PavilionPiano":
                add(p, "PavilionPiano", 1.5)
            elif src == "DJZone":
                add(p, "DJZone", 1.0)

    mat = pd.DataFrame.from_dict(scores, orient="index").fillna(0.0)
    if mat.empty:
        return mat
    active_cols = [c for c in ITEMS if c in mat.columns and mat[c].sum() > 0]
    return mat[active_cols]


def generate_synthetic_matrix(n_players: int = 180) -> pd.DataFrame:
    """Synthetic personas for offline testing when fewer than 10 live players exist."""
    rng = np.random.default_rng(42)
    personas = {
        "chill_social": {"Sakura": 4.0, "CozyIsland": 4.5, "PavilionPiano": 3.0, "Guitar_Hindi": 2.5, "Guitar_English": 2.0, "Fishing": 2.0},
        "fisher_story": {"Fishing": 5.0, "Storyline": 4.5, "Sakura": 3.0, "CozyIsland": 2.0, "Guitar_Global": 1.5},
        "action_gamer": {"ShooterIsland": 5.0, "RacingIsland": 4.5, "DJZone": 3.0, "Guitar_English": 1.5},
        "music_lover": {"DJZone": 4.5, "Guitar_Hindi": 4.0, "Guitar_English": 4.0, "Guitar_Global": 3.5, "PavilionPiano": 3.5, "Sakura": 2.0},
    }
    persona_names = list(personas.keys())
    rows = []
    for i in range(n_players):
        archetype = personas[persona_names[i % len(persona_names)]]
        row = {"player_hash": f"p_sim{i:03d}"}
        for item in ITEMS:
            base = archetype.get(item, 0.25)
            if rng.random() < (0.78 if item in archetype else 0.18):
                row[item] = round(max(0.0, rng.normal(base, 0.8)), 2)
            else:
                row[item] = 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("player_hash")


def load_matrix() -> tuple[pd.DataFrame, bool]:
    if LIVE_FILE.exists():
        raw = []
        for line in LIVE_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    raw.append(rec)
            except json.JSONDecodeError:
                continue
        if raw:
            df = pd.DataFrame(raw)
            if {"player_hash", "event_type"}.issubset(df.columns):
                mat = build_implicit_matrix_from_live(df)
                if mat.shape[0] >= 10 and mat.shape[1] >= 2:
                    return mat, False
    print("[INFO] Less than 10 valid live players yet — using SYNTHETIC Togetherland matrix (180 players) for testing.")
    return generate_synthetic_matrix(180), True


# --- Reusable model builders (fit once, serve many requests) ---

def fit_item_cf(train_mat: pd.DataFrame) -> pd.DataFrame:
    """Compute log1p-scaled Item-Item cosine similarity matrix once."""
    norm = np.log1p(train_mat)
    return pd.DataFrame(cosine_similarity(norm.T), index=train_mat.columns, columns=train_mat.columns)


def score_item_cf(user_raw: pd.Series, item_sim: pd.DataFrame, top_k: int = 3) -> list[tuple[str, float]]:
    unseen = user_raw[user_raw == 0].index
    if len(unseen) == 0:
        return []
    user_norm = np.log1p(user_raw)
    scores = item_sim.loc[unseen].dot(user_norm)
    ranked = scores.sort_values(ascending=False).head(top_k)
    return [(item, round(float(score), 3)) for item, score in ranked.items()]


def fit_svd(train_mat: pd.DataFrame, n_factors: int = 4) -> pd.DataFrame:
    """Fit TruncatedSVD once and return reconstructed score DataFrame."""
    norm = np.log1p(train_mat).to_numpy()
    k = max(1, min(n_factors, train_mat.shape[1] - 1, train_mat.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=42)
    user_factors = svd.fit_transform(norm)
    recon = user_factors @ svd.components_
    return pd.DataFrame(recon, index=train_mat.index, columns=train_mat.columns)


def score_svd(player_id: str, user_raw: pd.Series, recon_df: pd.DataFrame, top_k: int = 3) -> list[tuple[str, float]]:
    unseen = user_raw[user_raw == 0].index
    if len(unseen) == 0:
        return []
    ranked = recon_df.loc[player_id, unseen].sort_values(ascending=False).head(top_k)
    return [(item, round(float(score), 3)) for item, score in ranked.items()]


def score_popular(user_raw: pd.Series, pop_counts: pd.Series, top_k: int = 3) -> list[tuple[str, float]]:
    unseen = user_raw[user_raw == 0].index
    if len(unseen) == 0:
        return []
    ranked = pop_counts.loc[unseen].sort_values(ascending=False).head(top_k)
    return [(item, int(count)) for item, count in ranked.items()]


def recommend_popular(mat: pd.DataFrame, top_k: int = 3) -> list[tuple[str, int]]:
    pop = (mat > 0).sum(axis=0).sort_values(ascending=False).head(top_k)
    return [(item, int(count)) for item, count in pop.items()]


def ndcg_at_k(hidden_item: str, rec_items: list[str], k: int = 3) -> float:
    """Binary NDCG@K for a single held-out relevant item."""
    for rank, item in enumerate(rec_items[:k], start=1):
        if item == hidden_item:
            return float(1.0 / np.log2(rank + 1))
    return 0.0


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def evaluate_all_models(
    mat: pd.DataFrame,
    k: int = 3,
    n_repeats: int = 20,
    seed: int = 7,
) -> dict[str, dict]:
    """Shared leave-one-out evaluation across Popularity, Item-CF, and SVD.

    For each player with >= 2 active items and each repeat, masks one active
    item, refits every model on the masked training matrix ONLY, and evaluates
    on the exact same held-out item and unseen candidate set.
    """
    eligible = [pid for pid in mat.index if int((mat.loc[pid] > 0).sum()) >= 2]
    if not eligible:
        raise ValueError("Cannot run leave-one-out evaluation: no players have >= 2 active items.")
    rng = np.random.default_rng(seed)

    n_el = len(eligible)
    hr_mat = {name: np.zeros((n_repeats, n_el)) for name in ("popularity", "item_cf", "svd")}
    ndcg_mat = {name: np.zeros((n_repeats, n_el)) for name in ("popularity", "item_cf", "svd")}

    for r in range(n_repeats):
        for j, pid in enumerate(eligible):
            active = mat.loc[pid][mat.loc[pid] > 0].index.tolist()
            hidden = str(rng.choice(active))

            # Mask ONLY this held-out interaction on a single copy
            train_mat = mat.copy()
            train_mat.at[pid, hidden] = 0.0
            user_raw = train_mat.loc[pid]

            pop_counts = (train_mat > 0).sum(axis=0)
            sim_mat = fit_item_cf(train_mat)
            recon_df = fit_svd(train_mat, n_factors=4)

            preds = {
                "popularity": [it for it, _ in score_popular(user_raw, pop_counts, top_k=k)],
                "item_cf": [it for it, _ in score_item_cf(user_raw, sim_mat, top_k=k)],
                "svd": [it for it, _ in score_svd(pid, user_raw, recon_df, top_k=k)],
            }
            for name, rec_items in preds.items():
                hr_mat[name][r, j] = 1.0 if hidden in rec_items else 0.0
                ndcg_mat[name][r, j] = ndcg_at_k(hidden, rec_items, k=k)

    # Paired player-cluster bootstrap across ALL repeats simultaneously:
    # resample players with replacement and keep all repeats for each player together.
    boot_rng = np.random.default_rng(42)
    boot_idx = boot_rng.integers(0, n_el, size=(1000, n_el))

    summary = {}
    for name in ("popularity", "item_cf", "svd"):
        per_player_hr = hr_mat[name].mean(axis=0)
        per_repeat_hr = hr_mat[name].mean(axis=1)
        per_repeat_ndcg = ndcg_mat[name].mean(axis=1)
        boot_means = per_player_hr[boot_idx].mean(axis=1)
        summary[name] = {
            "n_players": n_el,
            "n_repeats": n_repeats,
            "hr_mean": float(per_repeat_hr.mean()),
            "hr_std": float(per_repeat_hr.std()),
            "ndcg_mean": float(per_repeat_ndcg.mean()),
            "ndcg_std": float(per_repeat_ndcg.std()),
            "ci_95": (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))),
        }

    diff_per_player = (hr_mat["item_cf"] - hr_mat["popularity"]).mean(axis=0)
    diff_boot = diff_per_player[boot_idx].mean(axis=1)
    summary["item_cf_minus_pop_ci"] = (
        float(diff_per_player.mean()),
        float(np.percentile(diff_boot, 2.5)),
        float(np.percentile(diff_boot, 97.5)),
    )
    return summary


def evaluate_chronological(
    df: pd.DataFrame,
    train_quantile: float = 0.70,
    k: int = 3,
) -> dict:
    """Chronological holdout: fit models on past events, evaluate on future NEW items.

    Splits raw events strictly by `ingested_at` timestamp (UTC). Evaluates each
    returning player present in both windows who tried at least one item in the
    future window that they had NOT tried in the training window.
    """
    if df.empty or "ingested_at" not in df.columns:
        return {"status": "missing_timestamps"}

    work = df.copy()
    work["_ts"] = pd.to_datetime(work["ingested_at"], utc=True, errors="coerce")
    work = work.dropna(subset=["_ts"])
    if len(work) < 2:
        return {"status": "insufficient_events"}

    cutoff = work["_ts"].quantile(train_quantile)
    train_df = work[work["_ts"] <= cutoff]
    test_df = work[work["_ts"] > cutoff]

    train_mat = build_implicit_matrix_from_live(train_df)
    test_mat = build_implicit_matrix_from_live(test_df)
    if train_mat.empty or test_mat.empty or train_mat.shape[1] < 2:
        return {"status": "insufficient_split_data", "cutoff": str(cutoff)}

    # Align test columns to training item universe
    common_items = [c for c in train_mat.columns if c in test_mat.columns]
    if not common_items:
        return {"status": "no_common_items", "cutoff": str(cutoff)}

    pop_counts = (train_mat > 0).sum(axis=0)
    sim_mat = fit_item_cf(train_mat)
    recon_df = fit_svd(train_mat, n_factors=4)

    overlap_players = sorted(set(train_mat.index) & set(test_mat.index))
    metrics = {name: {"hits": [], "recalls": [], "ndcgs": []} for name in ("popularity", "item_cf", "svd")}

    for pid in overlap_players:
        user_train = train_mat.loc[pid]
        seen = set(user_train[user_train > 0].index)
        future_active = set(test_mat.loc[pid][test_mat.loc[pid] > 0].index)
        new_future = (future_active - seen) & set(train_mat.columns)
        if not new_future:
            continue

        preds = {
            "popularity": [it for it, _ in score_popular(user_train, pop_counts, top_k=k)],
            "item_cf": [it for it, _ in score_item_cf(user_train, sim_mat, top_k=k)],
            "svd": [it for it, _ in score_svd(pid, user_train, recon_df, top_k=k)],
        }
        for name, recs in preds.items():
            rec_set = set(recs[:k])
            hit_items = rec_set & new_future
            metrics[name]["hits"].append(1.0 if hit_items else 0.0)
            metrics[name]["recalls"].append(len(hit_items) / len(new_future))
            # Binary NDCG@K against the set of future new items
            dcg = sum(1.0 / np.log2(rank + 1) for rank, it in enumerate(recs[:k], start=1) if it in new_future)
            idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(k, len(new_future)) + 1))
            metrics[name]["ndcgs"].append(dcg / idcg if idcg > 0 else 0.0)

    n_eval = len(metrics["popularity"]["hits"])
    if n_eval == 0:
        return {
            "status": "no_new_future_interactions",
            "cutoff": str(cutoff),
            "overlap_players": len(overlap_players),
            "train_players": int(train_mat.shape[0]),
            "test_players": int(test_mat.shape[0]),
        }

    out = {
        "status": "ok",
        "cutoff": str(cutoff),
        "train_players": int(train_mat.shape[0]),
        "test_players": int(test_mat.shape[0]),
        "overlap_players": len(overlap_players),
        "n_eval": n_eval,
    }
    for name, m in metrics.items():
        out[name] = {
            "hit_rate": float(np.mean(m["hits"])),
            "hits": int(sum(m["hits"])),
            "recall": float(np.mean(m["recalls"])),
            "ndcg": float(np.mean(m["ndcgs"])),
        }
    return out


def load_live_events() -> pd.DataFrame:
    """Load raw valid JSON dicts from data/events.jsonl (skipping malformed lines)."""
    if not LIVE_FILE.exists():
        return pd.DataFrame()
    raw = []
    for line in LIVE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                raw.append(rec)
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(raw) if raw else pd.DataFrame()


def main():
    mat, is_synthetic = load_matrix()
    mode = "SYNTHETIC DEMO" if is_synthetic else "LIVE TOGETHERLAND DATA"
    print(f"\n=== Togetherland Recommendation System ({mode}) ===")
    print(f"Matrix shape: {mat.shape[0]} players x {mat.shape[1]} items")
    print(f"Sparsity:     {(mat.to_numpy() == 0).mean():.1%} zeros")

    # Fit once and reuse across all example requests
    item_sim = fit_item_cf(mat)
    svd_recon = fit_svd(mat, n_factors=4)

    print("\n[Cold-Start Popularity Top-3]:", recommend_popular(mat, top_k=3))

    sample_pid = mat.index[0]
    user_raw = mat.loc[sample_pid]
    liked = user_raw[user_raw > 0].sort_values(ascending=False).to_dict()
    print(f"\nSample Player: {sample_pid}")
    print("  Already tried:", liked)
    print("  Item-CF Top-3:", score_item_cf(user_raw, item_sim, top_k=3))
    print("  SVD     Top-3:", score_svd(sample_pid, user_raw, svd_recon, top_k=3))

    out_sim = Path(__file__).parent / "outputs" / "item_similarity_matrix.csv"
    out_sim.parent.mkdir(exist_ok=True)
    item_sim.round(3).to_csv(out_sim)
    print(f"\nSaved Item-Item Similarity Matrix -> {out_sim}")

    eval_res = evaluate_all_models(mat, k=3, n_repeats=15, seed=7)
    n_el = eval_res["item_cf"]["n_players"]
    n_rep = eval_res["item_cf"]["n_repeats"]
    print(f"\n[Shared Leave-One-Out Evaluation — n={n_el} players (same players across {n_rep} repeats), refit per split]")
    for name in ("popularity", "item_cf", "svd"):
        m = eval_res[name]
        lo, hi = m["ci_95"]
        print(
            f"  {name:11s} | HitRate@3: {m['hr_mean']:.1%} ± {m['hr_std']:.1%} "
            f"(paired 95% CI [{lo:.1%}, {hi:.1%}]) "
            f"| NDCG@3: {m['ndcg_mean']:.3f} ± {m['ndcg_std']:.3f}"
        )
    diff_mean, diff_lo, diff_hi = eval_res["item_cf_minus_pop_ci"]
    print(f"  Item-CF - Popularity HR@3: {diff_mean:+.1%} (paired 95% CI [{diff_lo:+.1%}, {diff_hi:+.1%}])")

    if not is_synthetic:
        raw_df = load_live_events()
        chrono = evaluate_chronological(raw_df, train_quantile=0.70, k=3)
        print("\n[Chronological Holdout — 70% past / 30% future by ingested_at]")
        if chrono.get("status") == "ok":
            print(
                f"  Cutoff: {chrono['cutoff']} | Train: {chrono['train_players']} players | "
                f"Test: {chrono['test_players']} | Returning w/ new items: n={chrono['n_eval']}"
            )
            for name in ("popularity", "item_cf", "svd"):
                m = chrono[name]
                print(
                    f"  {name:11s} | HitRate@3: {m['hit_rate']:.1%} ({m['hits']}/{chrono['n_eval']}) "
                    f"| Recall@3: {m['recall']:.1%} | NDCG@3: {m['ndcg']:.3f}"
                )
        else:
            print(f"  Skipped ({chrono.get('status')}) — need longer multi-day window.")


if __name__ == "__main__":
    main()
