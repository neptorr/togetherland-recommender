# Togetherland Recommendation System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![CI](https://github.com/neptorr/togetherland-recommender/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![HitRate@3](https://img.shields.io/badge/Item--CF%20HitRate%403-71.4%25-38bdf8)

An **implicit-feedback recommendation system** built on live gameplay data from **`[ RELAPSE ] Togetherland | CH 1`** (Roblox).

Instead of explicit 1–5 star ratings (which games rarely have), this builds a `player_hash × item` affinity matrix from real in-game actions — island dwell time, realm visits, fishing catches, shooter matches, storyline progression, and music plays — and compares **Item-Item Collaborative Filtering**, **TruncatedSVD**, and a **Popularity baseline** using Leave-One-Out `HitRate@3`.

> **Privacy note:** Raw player logs (`data/events.jsonl`) are ignored in Git. Only the anonymized aggregate `assets/item_similarity_matrix.csv` and chart are committed.

---

## Live Evaluation Results (`38 active players × 8 active items`)

- **Matrix sparsity:** **`70.1%` zeros** *(items with no per-player events in this window — `DJZone` server-level plays, `PavilionPiano`, and `Guitar_Global` — are excluded automatically; `C.Hindi` / `C.English` guitar variants are merged into `Guitar_Hindi` / `Guitar_English`)*
- **Cold-start Popularity Top-3:** `Guitar_English` (18 players), `Guitar_Hindi` (16), `Fishing` (15)

| Model | Leave-One-Out `HitRate@3` | Takeaway |
| :--- | ---: | :--- |
| **Popularity Baseline** | **`75.0%`** | Hard to beat on very small, sparse early datasets |
| **Item-Item CF (Cosine)** | **`71.4%`** | Beats SVD by **+14.3 pp**; interpretable & fast in Luau |
| **TruncatedSVD (`k=4`)** | **`57.1%`** | Needs denser player-item history to shine |

> **Honest ML takeaway:** Testing against a simple popularity baseline revealed why hybrid cold-start fallback matters. With only `38` active players across the 8 observed items, popularity slightly outperforms CF/SVD — so using popularity for new/sparse users and switching to Item-CF once a player builds history gives the best experience.

![Togetherland Recommender Results](assets/recommender_eval_live.png)

---

## What I Learned From the Data

- **Real player groups showed up fast:** Even with 38 active players, action fans paired `RacingIsland` and `ShooterIsland`, chill players paired `Sakura` and `CozyIsland`, and fishers tended to play Hindi guitar.
- **Simple popularity still wins early:** With 70.1% sparsity, a basic popularity list (`75.0%`) edged out Item-CF (`71.4%`) and SVD (`57.1%`). That’s why keeping popularity as a cold-start fallback matters.
- **Data cleanup changed the picture:** Merging `C.Hindi`/`C.English` into the main Guitar playlists and dropping empty/server-only rows (`DJZone`, `PavilionPiano`, `Guitar_Global`) cut sparsity from 78.2% to 70.1% and made the similarity matrix way cleaner.
- **Next step:** Collect more multi-player sessions so collaborative filtering and SVD have enough overlap to pull ahead of popularity.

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
2. **Item-Item Collaborative Filtering (Cosine Similarity):** Recommends untried activities using `"players who enjoyed X also tried Y"`. Exports [`assets/item_similarity_matrix.csv`](assets/item_similarity_matrix.csv), small enough to embed directly inside Roblox `Luau`.
3. **Matrix Factorization (`TruncatedSVD`):** Learns `k=4` latent taste factors across player styles.
4. **Cold-Start Fallback:** Falls back to popularity ranking for brand-new players with no history.
5. **Leave-One-Out Evaluation (`HitRate@3`):** Holds out one active item per player (with `≥ 2` active items) and measures how often each model ranks it in the Top 3.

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
