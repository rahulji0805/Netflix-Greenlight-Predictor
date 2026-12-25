"""Pre-release features only. Post-release columns are rejected explicitly."""
import re

import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

LEAKY = ["imdb_votes", "tmdb_score", "tmdb_popularity"]
BANNED = {"imdb_score", *LEAKY}
SNAPSHOT_YEAR = 2022  # the data was collected in July 2022


def catalogue_counts(rows):
    """Titles in the whole catalogue per person (definition given in the brief)."""
    r = rows.drop_duplicates(["id", "person_id"])[["id", "person_id"]].copy()
    r["n"] = r.groupby("person_id")["id"].transform("size")
    return r


def past_counts(rows, year):
    """Titles per person released in strictly earlier years than the title itself."""
    r = rows.drop_duplicates(["id", "person_id"])[["id", "person_id"]].copy()
    r["year"] = r["id"].map(year)
    r["n"] = r.groupby("person_id")["year"].rank(method="min") - 1
    return r


def people_features(credits, titles, past_only=False):
    """cast_size, star_power (mean count of the top 3 billed actors), director_exp (max count)."""
    actors = credits[credits["role"] == "ACTOR"]
    directors = credits[credits["role"] == "DIRECTOR"]
    year = titles.set_index("id")["release_year"]
    count = (lambda r: past_counts(r, year)) if past_only else catalogue_counts
    a, d = count(actors), count(directors)
    return pd.DataFrame({
        "cast_size": a.groupby("id").size(),
        "star_power": a.groupby("id").head(3).groupby("id")["n"].mean(),  # file is in billing order
        "director_exp": d.groupby("id")["n"].max(),
    })


class FeatureBuilder:
    """Turns raw titles into the model matrix, with the same columns for training and new ideas."""

    def fit(self, df):
        self.mlb = MultiLabelBinarizer().fit(df["genres"])
        self.genres = list(self.mlb.classes_)
        self.ratings = sorted(df["age_certification"].fillna("Unknown").unique())
        return self

    def transform(self, df):
        """df needs cast_size, star_power and director_exp columns next to the raw ones."""
        unknown = {g for row in df["genres"] for g in row} - set(self.genres)
        if unknown:
            raise ValueError(f"Unknown genres: {sorted(unknown)}. Choose from {self.genres}")
        countries = df["production_countries"]
        X = pd.DataFrame({
            "is_movie": df["type"] == "MOVIE",
            "runtime": df["runtime"],
            "title_age": SNAPSHOT_YEAR - df["release_year"],
            "seasons": df["seasons"].fillna(0),
            "num_genres": df["genres"].str.len(),
            "cast_size": df["cast_size"].fillna(0),
            "star_power": df["star_power"].fillna(0),
            "director_exp": df["director_exp"].fillna(0),
            "is_US": countries.apply(lambda c: "US" in c),
            "is_India": countries.apply(lambda c: "IN" in c),
            "is_other": countries.apply(lambda c: any(k not in ("US", "IN") for k in c)),
        }, index=df.index)
        genres = pd.DataFrame(self.mlb.transform(df["genres"]), index=df.index,
                              columns=[f"genre_{g}" for g in self.genres])
        age = df["age_certification"].fillna("Unknown")
        ratings = pd.DataFrame({f"rating_{r}": age == r for r in self.ratings}, index=df.index)
        X = pd.concat([X, genres, ratings], axis=1).astype(float)
        X.columns = [re.sub(r"\W", "_", c) for c in X.columns]
        assert not BANNED & set(X.columns), "leakage"
        return X


def add_people(df, credits, titles, past_only=False):
    return df.merge(people_features(credits, titles, past_only), left_on="id", right_index=True, how="left")
