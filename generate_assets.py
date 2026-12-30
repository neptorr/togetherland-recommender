"""
Generate anonymized aggregate visualization for the Recommender README:
  - Item-Item Cosine Similarity Heatmap (active Togetherland activities)
  - Shared Leave-One-Out HitRate@3 & NDCG@3 Comparison
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from recommender import evaluate_all_models, fit_item_cf, load_matrix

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


def main():
    mat, is_synthetic = load_matrix()
    mode = "SYNTHETIC DEMO" if is_synthetic else f"LIVE DATA ({mat.shape[0]} players x {mat.shape[1]} items)"

    sim = fit_item_cf(mat)
    sim.round(3).to_csv(ASSETS_DIR / "item_similarity_matrix.csv")

    eval_res = evaluate_all_models(mat, k=3, n_repeats=15, seed=7)
    n_el = eval_res["item_cf"]["n_players"]
    print(f"Mode: {mode} | Eligible n={n_el} | Sparsity: {(mat.to_numpy() == 0).mean():.1%}")
    for name in ("popularity", "item_cf", "svd"):
        m = eval_res[name]
        lo, hi = m["ci_95"]
        print(
            f"  {name:11s}: HR@3={m['hr_mean']:.1%} ± {m['hr_std']:.1%} "
            f"(paired CI [{lo:.1%}, {hi:.1%}]) | NDCG@3={m['ndcg_mean']:.3f} ± {m['ndcg_std']:.3f}"
        )
    dm, dlo, dhi = eval_res["item_cf_minus_pop_ci"]
    print(f"  Item-CF - Popularity: {dm:+.1%} (paired 95% CI [{dlo:+.1%}, {dhi:+.1%}])")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.suptitle(f"Togetherland Implicit-Feedback Recommender — {mode}", fontsize=13.5, fontweight="bold", y=0.98)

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

    labels = ["Popularity\nBaseline", "TruncatedSVD\n(k=4 factors)", "Item-Item CF\n(Cosine)"]
    keys = ["popularity", "svd", "item_cf"]
    means = [eval_res[k]["hr_mean"] * 100 for k in keys]
    stds = [eval_res[k]["hr_std"] * 100 for k in keys]
    ndcgs = [eval_res[k]["ndcg_mean"] for k in keys]
    bar_colors = ["#64748b", "#a78bfa", "#38bdf8"]

    bars = ax2.bar(labels, means, yerr=stds, capsize=5, color=bar_colors, width=0.58,
                   error_kw={"ecolor": "#e2e8f0", "lw": 1.3})
    for bar, m, nd in zip(bars, means, ndcgs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, m + 9.0,
            f"{m:.1f}%\n(NDCG {nd:.2f})", ha="center", fontweight="bold", fontsize=9,
        )
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Leave-One-Out HitRate@3 (%)")
    ax2.set_title(f"Shared LOO Eval (n={n_el}, 15 repeats, Sparsity {(mat.to_numpy() == 0).mean():.1%})", fontweight="bold")
    ax2.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "recommender_eval_v2.png"
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
