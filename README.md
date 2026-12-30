# Togetherland Recommendation System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![CI](https://github.com/neptorr/togetherland-recommender/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![HitRate@3](https://img.shields.io/badge/Item--CF%20HitRate%403-73.3%25-38bdf8)

An **implicit-feedback recommendation system** built on live gameplay data from **`[ RELAPSE ] Togetherland | CH 1`** (Roblox).

Instead of explicit 1–5 star ratings (which games rarely have), this builds a `player_hash × item` affinity matrix from real in-game actions — island dwell time, realm visits, fishing catches, shooter matches, storyline progression, and music plays — and compares **Item-Item Collaborative Filtering**, **TruncatedSVD**, and a **Popularity baseline** using Leave-One-Out `HitRate@3`.

> **Privacy note:** Raw player logs (`data/events.jsonl`) are ignored in Git. Only the anonymized aggregate `assets/item_similarity_matrix.csv` and chart are committed.

---

## Live Evaluation Results (`38 active players × 8 active items`)

- **Matrix sparsity:** **`70.1%` zeros** *(items with no per-player events in this window — `DJZone` server-level plays, `PavilionPiano`, and `Guitar_Global` — are excluded automatically; `C.Hindi` / `C.English` guitar variants are merged into `Guitar_Hindi` / `Guitar_English`)*
- **Evaluation protocol:** Shared leave-one-out split across the **same `n=28` eligible players** repeated **`15` times** (not 420 independent players), refitting every model on the masked training matrix only. CIs use a **paired player-cluster bootstrap** across all repeats.
- **Cold-start Popularity Top-3:** `Guitar_English` (18 players), `Guitar_Hindi` (16), `Fishing` (15)

| Model | `HitRate@3` (15 repeats) | Paired `95% CI` | `NDCG@3` |
| :--- | ---: | ---: | ---: |
| **Item-Item CF (Cosine)** | **`73.3% ± 2.6%`** | `[57.4%, 86.7%]` | **`0.558 ± 0.027`** |
| **Popularity Baseline** | **`72.6% ± 5.0%`** | `[58.1%, 85.5%]` | **`0.556 ± 0.052`** |
| **TruncatedSVD (`k=4`)** | **`58.8% ± 2.6%`** | `[40.2%, 75.2%]` | **`0.455 ± 0.019`** |

- **Paired difference (`Item-CF − Popularity`):** **`+0.7%`** (`95% CI: [-20.2%, +20.7%]`) — zero statistically meaningful gap yet at `n=28`.

> **Honest takeaway:** Across 15 shared splits, **Item-CF and Popularity are statistically indistinguishable** (`95% CI` spans `-20.2%` to `+20.7%`). Using popularity as a cold-start fallback and switching to Item-CF once a player builds history is the safest choice until more multi-player data arrives.

### Chronological Holdout (70% Past / 30% Future by `ingested_at`)
`evaluate_chronological()` splits raw events strictly by UTC timestamp (`cutoff: 2026-12-29 19:10:29 UTC`, `30` train players / `16` test players) and scores whether models trained **only on the past** predict genuinely **new future items** tried by returning players:

| Model | `HitRate@3` | `Recall@3` | `NDCG@3` |
| :--- | ---: | ---: | ---: |
| **Popularity** | `100.0%` (`3/3`) | `100.0%` | `0.877` |
| **Item-Item CF** | `66.7%` (`2/3`) | `66.7%` | `0.667` |
| **TruncatedSVD (`k=4`)** | `66.7%` (`2/3`) | `66.7%` | `0.667` |

*(Only `n=3` returning players tried a brand-new item during this 49.5h window — far too small to rank models, so this is included as a working leakage-free temporal benchmark that scales automatically as more days of data are collected.)*

![Togetherland Recommender Results](assets/recommender_eval_v2.png)

---

## What I Learned From the Data

- **Real player groups showed up fast:** Even with 38 active players, action fans paired `RacingIsland` and `ShooterIsland`, chill players paired `Sakura` and `CozyIsland`, and fishers tended to play Hindi guitar.
- **Item-CF and Popularity are tied early:** With only `n=28` eligible players and 70.1% sparsity, Item-CF (`73.3% ± 2.6%`, `NDCG@3 = 0.558`) barely edges out Popularity (`72.6% ± 5.0%`, `NDCG@3 = 0.556`) with overlapping CIs. That’s why keeping popularity as a cold-start fallback matters.
- **Data cleanup changed the picture:** Merging `C.Hindi`/`C.English` into the main Guitar playlists and dropping empty/server-only rows (`DJZone`, `PavilionPiano`, `Guitar_Global`) cut sparsity from 78.2% to 70.1% and made the similarity matrix way cleaner.
- **Known limitation & next step:** Interaction weights (`fish=2.0`, `shooter=3.0`, etc.) are manual starting values and haven't been tuned against future retention yet. Next step is collecting more players and validating weights on a chronological holdout.

---

## Real Player Archetypes Discovered

Even with 38 active players, the `log1p`-scaled cosine similarity matrix (`assets/item_similarity_matrix.csv`) already uncovered clear gameplay clusters:

- **Scenic / Chill:** `Sakura` ↔ `CozyIsland` (**`0.63`**)
- **Competitive / Action:** `RacingIsland` ↔ `ShooterIsland` (**`0.69`**)
- **Music Lovers:** `Guitar_English` ↔ `Guitar_Hindi` (**`0.59`**)
- **Relaxed Hangout:** `Fishing` ↔ `Guitar_Hindi` (**`0.46`**)
- **Story Explorers:** `Storyline` ↔ `CozyIsland` (**`0.46`**)

---

## How It Works (`recommender.py`)

1. **Implicit Strength Matrix + `np.log1p` Scaling:** Dampens power users so 500 fish caught don't drown out other interests.
2. **Fit Once, Serve Many:** `fit_item_cf()` computes the cosine similarity matrix once and `fit_svd()` fits `TruncatedSVD` (`k=4`) once; `score_item_cf()`, `score_svd()`, and `score_popular()` reuse them across requests. Exports [`assets/item_similarity_matrix.csv`](assets/item_similarity_matrix.csv).
3. **Cold-Start Fallback:** Falls back to popularity ranking for brand-new players with no history.
4. **Shared Leave-One-Out Evaluation (`evaluate_all_models`):** For each eligible player and repeat, masks one active item, refits all three models on the masked training matrix only, and reports `HitRate@3`, `NDCG@3`, and bootstrap 95% CIs on the exact same held-out item.

---

## Running Locally

```powershell
pip install -r requirements.txt
python recommender.py
```

If fewer than 10 live players exist in `data/events.jsonl`, `recommender.py` automatically falls back to a clearly labeled **180-player synthetic demo** matching Togetherland's schema so anyone can run and verify it immediately.

---

## Related Repo
- **Telemetry & ML Pipeline (separate project):** https://github.com/neptorr/togetherland-telemetry-ml

## License
Licensed under the [MIT License](LICENSE).
