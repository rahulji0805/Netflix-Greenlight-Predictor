"""Load the Kaggle files and define the target."""
import ast
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, REPORTS = ROOT / "data", ROOT / "reports"
KAGGLE_SLUG = "victorsoeiro/netflix-tv-shows-and-movies"
HIT_THRESHOLD = 7.0


def download(dest=DATA):
    """Fetch titles.csv and credits.csv from Kaggle (public dataset)."""
    import kagglehub

    src = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    dest.mkdir(exist_ok=True)
    for name in ("titles.csv", "credits.csv"):
        shutil.copy(next(src.rglob(name)), dest / name)
    print("Saved to", dest)


def load(folder=DATA):
    """Return (scored titles with target, all titles, credits)."""
    folder = Path(folder)
    if not (folder / "titles.csv").exists() or not (folder / "credits.csv").exists():
        raise SystemExit(f"titles.csv / credits.csv not found in {folder}. "
                         "Run `python -m greenlight download` or copy them there.")
    titles = pd.read_csv(folder / "titles.csv").drop_duplicates("id")
    credits = pd.read_csv(folder / "credits.csv")
    for col in ("genres", "production_countries"):
        titles[col] = titles[col].fillna("[]").apply(ast.literal_eval)  # stored as text
    df = titles.dropna(subset=["imdb_score"]).reset_index(drop=True)
    df["hit"] = (df["imdb_score"] >= HIT_THRESHOLD).astype(int)
    return df, titles, credits
