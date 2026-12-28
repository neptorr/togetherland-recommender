# Togetherland Recommendation System

A student project exploring **implicit-feedback recommendation systems** using gameplay data from my Roblox game **`[ RELAPSE ] Togetherland | CH 1`**.

Instead of explicit 1–5 star ratings (which games rarely have), this recommends untried **islands, activities, and music playlists** from player behavior like dwell time, island visits, fish catches, shooter matches, storyline progress, and music plays.

## What's Inside (`recommender.py`)
- **Implicit Feedback + Log Scaling (`np.log1p`):** Builds a `player_hash × item` matrix and dampens heavy power users so one activity doesn't dominate everything.
- **Item-Item Collaborative Filtering (Cosine Similarity):** Finds similar activities (`"players who enjoyed X also tried Y"`) and saves a small `item_similarity_matrix.csv` that can be embedded directly in Roblox `Luau`.
- **Matrix Factorization (`TruncatedSVD`):** Learns latent taste factors across different player styles.
- **Cold-Start Fallback:** Uses popularity ranking when a brand-new player has no history yet.
- **Leave-One-Out Evaluation (`HitRate@3`):** Hides one active item per player to compare how often Item-CF vs. SVD ranks it in the Top 3.

## Running Locally

```powershell
pip install -r requirements.txt
python recommender.py
```

If there are fewer than 10 live players in `data/events.jsonl`, the script automatically generates a clearly labeled **180-player synthetic demo** matching Togetherland's schema so you can run and test everything right away.

## License
Licensed under the [MIT License](LICENSE).
