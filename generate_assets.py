"""
Generate clean, anonymized aggregate visualization for the Recommender README:
  - Item-Item Cosine Similarity Heatmap (11 Togetherland activities)
  - Offline Leave-One-Out HitRate@3 Comparison (Item-CF vs SVD vs Popularity)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

from recommender import load_matrix, evaluate_hit_rate, recommend_popular

ASSETS_DIR = Path(__file__).parent / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f8fafc",
    "grid.color": "#334155",
    "grid.alpha": 0.6,
    "font.size": 9.5,
})


def evaluate_popularity_baseline(mat: pd.DataFrame, k: int = 3) -> float:
    rng = np.random.default_rng(7)
    hits, total = 0, 0
    for pid in mat.index:
        active = mat.loc[pid][mat.loc[pid] > 0].index.tolist()
        if len(active) < 2:
            continue
        hidden = rng.choice(active)
        masked = mat.copy()
        masked.loc[pid, hidden] = 0.0
        unseen = masked.loc[pid][masked.loc[pid] == 0].index
        pop = (masked[unseen] > 0).sum(axis=0).sort_values(ascending=False).head(k).index.tolist()
        hits += int(hidden in pop)
        total += 1
    return hits / total if total > 0 else 0.0


def main():
    mat, is_synthetic = load_matrix()
    mode = "SYNTHETIC DEMO" if is_synthetic else f"LIVE DATA ({mat.shape[0]} players x {mat.shape[1]} items)"

    norm = np.log1p(mat)
    sim = pd.DataFrame(cosine_similarity(norm.T), index=mat.columns, columns=mat.columns)

    # Save anonymized aggregate matrix for Roblox Luau usage
    sim.round(3).to_csv(ASSETS_DIR / "item_similarity_matrix.csv")

    hr_cf = evaluate_hit_rate(mat, method="item_cf", k=3)
    hr_svd = evaluate_hit_rate(mat, method="svd", k=3)
    hr_pop = evaluate_popularity_baseline(mat, k=3)

    print(f"Mode: {mode}")
    print(f"Sparsity: {(mat.to_numpy() == 0).mean():.1%}")
    print(f"HitRate@3 -> Item-CF: {hr_cf:.1%} | SVD: {hr_svd:.1%} | Popularity: {hr_pop:.1%}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.suptitle(f"Togetherland Implicit-Feedback Recommender — {mode}", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel 1: Cosine Similarity Heatmap
    im = ax1.imshow(sim.values, cmap="magma", vmin=0, vmax=1)
    ax1.set_xticks(range(len(sim.columns)))
    ax1.set_yticks(range(len(sim.index)))
    ax1.set_xticklabels(sim.columns, rotation=40, ha="right", fontsize=8.5)
    ax1.set_yticklabels(sim.index, fontsize=8.5)
    for i in range(len(sim.index)):
        for j in range(len(sim.columns)):
            val = sim.values[i, j]
            if val >= 0.05:
                txt_color = "#0f172a" if val > 0.65 else "#f8fafc"
                ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color=txt_color)
    ax1.set_title("Item-Item Cosine Similarity (log1p Implicit Matrix)", fontweight="bold")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")

    # Panel 2: HitRate@3 Comparison
    models = ["Popularity\nBaseline", "TruncatedSVD\n(k=4 factors)", "Item-Item CF\n(Cosine)"]
    scores = [hr_pop * 100, hr_svd * 100, hr_cf * 100]
    bar_colors = ["#64748b", "#a78bfa", "#38bdf8"]
    bars = ax2.bar(models, scores, color=bar_colors, width=0.58)
    for bar, s in zip(bars, scores):
        ax2.text(bar.get_x() + bar.get_width() / 2, s + 1.8, f"{s:.1f}%", ha="center", fontweight="bold", fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Leave-One-Out HitRate@3 (%)")
    ax2.set_title(f"Offline Ranking Evaluation (Sparsity: {(mat.to_numpy() == 0).mean():.1%})", fontweight="bold")
    ax2.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "recommender_eval_live.png"
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
