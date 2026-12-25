"""Synthetic data with the same columns as the Kaggle files. For tests and the site demo, never for results."""
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["drama", "comedy", "thriller", "action", "romance", "documentation", "crime", "horror", "animation", "family",
          "fantasy", "scifi", "european", "music", "history", "reality", "sport", "war", "western"]


def write(folder, n=1500):
    r, folder = np.random.default_rng(0), Path(folder)
    kind = r.choice(["MOVIE", "SHOW"], n, p=[0.64, 0.36])
    genres = [[str(g) for g in r.choice(GENRES, r.integers(0, 4), replace=False)] for _ in range(n)]
    score = 6.3 + 0.6 * (kind == "SHOW") + np.array([0.9 * ("documentation" in g) + 0.4 * ("crime" in g) - 0.7 * ("horror" in g) for g in genres]) + r.normal(0, 1, n)
    pd.DataFrame(dict(
        id=[f"t{i}" for i in range(n)], title=[f"Title {i}" for i in range(n)], type=kind,
        description="A quiet village hides a secret that nobody dares to name.",
        release_year=np.clip(2022 - r.exponential(6, n).astype(int), 1945, 2022),
        age_certification=r.choice(["TV-MA", "R", "PG-13", None], n), runtime=r.integers(20, 160, n),
        genres=[str(g) for g in genres],
        production_countries=[str([str(c) for c in r.choice(["US", "IN", "GB"], r.integers(0, 3), replace=False)]) for _ in range(n)],
        seasons=np.where(kind == "SHOW", r.integers(1, 8, n), np.nan),
        imdb_score=np.where(r.random(n) < 0.08, np.nan, score.clip(1, 10).round(1)),
        imdb_votes=r.integers(5, 10**5, n).astype(float), tmdb_popularity=r.random(n),
        tmdb_score=score + r.normal(0, 0.3, n))).to_csv(folder / "titles.csv", index=False)
    m = n * 10
    person = r.integers(0, n * 2, m)
    pd.DataFrame(dict(person_id=person, id=[f"t{i}" for i in r.integers(0, n, m)], name=[f"Person {p}" for p in person],
                      character="x", role=r.choice(["ACTOR", "DIRECTOR"], m, p=[0.94, 0.06]))).to_csv(folder / "credits.csv", index=False)
