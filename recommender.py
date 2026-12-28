"""
Stage 5: Implicit-Feedback Recommendation System for Togetherland
------------------------------------------------------------------
What you learn here:
  1. Explicit vs. Implicit Feedback:
     Games rarely have 1-5 star ratings. Instead we build a strength score
     from real behavior (dwell time, fish catches, shooter matches, music plays).
  2. Item-Item Collaborative Filtering (Cosine Similarity):
     "Players who loved X also loved Y" — interpretable & easy to ship in Luau!
  3. Matrix Factorization (TruncatedSVD):
     Discovers latent player archetypes (e.g., Chill Social vs. Competitive Action).
  4. Offline Ranking Evaluation (HitRate@K & Precision@K):
     Hold out 1 item per player and measure how often it lands in the Top-K recs.
  5. Cold-Start Fallback:
     Popularity-based recommendations for brand-new players with zero history.

Works automatically on LIVE data (data/events.jsonl) once >= 10 unique players exist,
otherwise generates a clearly labeled SYNTHETIC multi-player demo matching Togetherland.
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
        if item not in ITEMS or not player or str(player).startswith("server_"):
            return
        scores.setdefault(player, {})
        scores[player][item] = scores[player].get(item, 0.0) + weight

    for _, row in df.iterrows():
        p = row.get("player_hash")
        et = row.get("event_type")
        realm = row.get("realm")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}

        if et == "pos_sample" and realm in ITEMS:
            add(p, realm, 0.25)  # ~2s sample dwell weight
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
            if src == "Guitar" and pl in ("English", "Hindi", "Global"):
                add(p, f"Guitar_{pl}", 2.0)
            elif src == "PavilionPiano":
                add(p, "PavilionPiano", 1.5)
            elif src == "DJZone":
                add(p, "DJZone", 1.0)

    mat = pd.DataFrame.from_dict(scores, orient="index").fillna(0.0)
    for col in ITEMS:
        if col not in mat.columns:
            mat[col] = 0.0
    return mat[ITEMS]


def generate_synthetic_matrix(n_players: int = 180) -> pd.DataFrame:
    """Realistic Togetherland personas for learning & testing before launch."""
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
            # Simulate sparsity: players haven't tried every activity yet
            if rng.random() < (0.78 if item in archetype else 0.18):
                row[item] = round(max(0.0, rng.normal(base, 0.8)), 2)
            else:
                row[item] = 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("player_hash")


def load_matrix() -> tuple[pd.DataFrame, bool]:
    if LIVE_FILE.exists():
        raw = [json.loads(line) for line in LIVE_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(raw)
        if not df.empty:
            real_players = df[~df["player_hash"].astype(str).str.startswith("server_")]["player_hash"].nunique()
            if real_players >= 10:
                return build_implicit_matrix_from_live(df), False
    print("[INFO] Less than 10 live players yet — using SYNTHETIC Togetherland matrix (180 players) for learning.")
    return generate_synthetic_matrix(180), True


def recommend_item_cf(mat: pd.DataFrame, player_id: str, top_k: int = 3) -> list[tuple[str, float]]:
    # Log-scale dampens power users so 500 fish don't drown out everything else
    norm = np.log1p(mat)
    item_sim = pd.DataFrame(
        cosine_similarity(norm.T),
        index=mat.columns,
        columns=mat.columns,
    )
    user_vec = norm.loc[player_id]
    unseen = user_vec[user_vec == 0].index
    if len(unseen) == 0:
        return []

    scores = item_sim.loc[unseen].dot(user_vec)
    ranked = scores.sort_values(ascending=False).head(top_k)
    return [(item, round(float(score), 3)) for item, score in ranked.items()]


def recommend_svd(mat: pd.DataFrame, player_id: str, n_factors: int = 4, top_k: int = 3) -> list[tuple[str, float]]:
    norm = np.log1p(mat).to_numpy()
    svd = TruncatedSVD(n_components=min(n_factors, mat.shape[1] - 1), random_state=42)
    user_factors = svd.fit_transform(norm)
    recon = user_factors @ svd.components_

    recon_df = pd.DataFrame(recon, index=mat.index, columns=mat.columns)
    unseen = mat.loc[player_id][mat.loc[player_id] == 0].index
    ranked = recon_df.loc[player_id, unseen].sort_values(ascending=False).head(top_k)
    return [(item, round(float(score), 3)) for item, score in ranked.items()]


def recommend_popular(mat: pd.DataFrame, top_k: int = 3) -> list[tuple[str, float]]:
    pop = (mat > 0).sum(axis=0).sort_values(ascending=False).head(top_k)
    return [(item, int(count)) for item, count in pop.items()]


def evaluate_hit_rate(mat: pd.DataFrame, method: str = "item_cf", k: int = 3) -> float:
    """Leave-one-out evaluation: hide 1 active item per player, check if it's in Top-K."""
    rng = np.random.default_rng(7)
    hits, total = 0, 0
    for pid in mat.index:
        active = mat.loc[pid][mat.loc[pid] > 0].index.tolist()
        if len(active) < 2:
            continue
        hidden = rng.choice(active)
        masked = mat.copy()
        masked.loc[pid, hidden] = 0.0

        recs = recommend_item_cf(masked, pid, top_k=k) if method == "item_cf" else recommend_svd(masked, pid, top_k=k)
        rec_items = [item for item, _ in recs]
        hits += int(hidden in rec_items)
        total += 1

    return hits / total if total > 0 else 0.0


def main():
    mat, is_synthetic = load_matrix()
    mode = "SYNTHETIC DEMO" if is_synthetic else "LIVE TOGETHERLAND DATA"
    print(f"\n=== Stage 5: Togetherland Recommendation System ({mode}) ===")
    print(f"Matrix shape: {mat.shape[0]} players x {mat.shape[1]} items")
    print(f"Sparsity:     {(mat.to_numpy() == 0).mean():.1%} zeros")

    # 1. Cold-start recommendations (for a brand-new player)
    print("\n[Cold-Start Popularity Top-3]:", recommend_popular(mat, top_k=3))

    # 2. Example personalized recommendations
    sample_pid = mat.index[0]
    liked = mat.loc[sample_pid][mat.loc[sample_pid] > 0].sort_values(ascending=False).to_dict()
    print(f"\nSample Player: {sample_pid}")
    print("  Already tried:", liked)
    print("  Item-CF Top-3:", recommend_item_cf(mat, sample_pid, top_k=3))
    print("  SVD     Top-3:", recommend_svd(mat, sample_pid, top_k=3))

    # 3. Export item-item similarity table (ready to paste into Roblox Luau later!)
    norm = np.log1p(mat)
    sim = pd.DataFrame(cosine_similarity(norm.T), index=mat.columns, columns=mat.columns).round(3)
    out_sim = Path(__file__).parent / "outputs" / "item_similarity_matrix.csv"
    out_sim.parent.mkdir(exist_ok=True)
    sim.to_csv(out_sim)
    print(f"\nSaved Item-Item Similarity Matrix -> {out_sim}")

    # 4. Offline evaluation (HitRate@3)
    hr_cf = evaluate_hit_rate(mat, method="item_cf", k=3)
    hr_svd = evaluate_hit_rate(mat, method="svd", k=3)
    print(f"\n[Offline Evaluation — Leave-One-Out HitRate@3]")
    print(f"  Item-CF HitRate@3: {hr_cf:.1%}")
    print(f"  SVD     HitRate@3: {hr_svd:.1%}")


if __name__ == "__main__":
    main()
