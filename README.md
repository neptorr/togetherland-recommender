# Togetherland — Implicit-Feedback Recommendation System

A standalone **Recommendation System** built for **`[ RELAPSE ] Togetherland | CH 1`** (Roblox), recommending untried **islands, activities, and music playlists** from implicit player behavior—plus a companion **in-game contextual `For You` music recommender** with cold-start country priors, live skip adaptation, and persistent DataStore profiles.

## Algorithms Covered
1. **Implicit Feedback Weighting + Log Scaling (`np.log1p`)** — builds a `player_hash × item` matrix from dwell time, island transitions, fishing catches, shooter matches, storyline progression, and music plays without requiring star ratings.
2. **Item-Item Collaborative Filtering (Cosine Similarity)** — computes interpretable `"players who loved X also loved Y"` scores and exports a compact `item_similarity_matrix.csv` ready to embed directly in `Luau`.
3. **Matrix Factorization (`TruncatedSVD`)** — uncovers latent player archetypes (*chill social*, *fisher/story*, *action gamer*, *music lover*).
4. **Cold-Start Popularity Fallback** — provides sensible Top-3 suggestions for brand-new players with zero history.
5. **Leave-One-Out Ranking Evaluation (`HitRate@3`)** — masks 1 active item per player to compare Item-CF vs. SVD ranking quality.

## Run Locally

```powershell
pip install -r requirements.txt
python recommender.py
```

If `data/events.jsonl` has fewer than 10 unique live players, the script automatically generates a clearly labeled **180-player synthetic demo** matching Togetherland's exact schema so you can run and study the pipeline immediately.

## Author
**Aryan Kumar** (`@neptorr`)
