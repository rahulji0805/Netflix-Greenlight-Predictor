"""Export the trained models and the catalogue to docs/data.json, for the 3D website."""
import json

import numpy as np

from . import plots
from .data import ROOT


def compact(node):
    """[feature, threshold, left, right, cover] or, for a leaf, [value, cover]."""
    if "split_index" not in node:
        return [node["leaf_value"], node.get("leaf_count", 1)]
    assert node["decision_type"] == "<="
    return [node["split_feature"], node["threshold"], compact(node["left_child"]), compact(node["right_child"]),
            node["internal_count"]]


def trees(model):
    return [compact(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]


def export(df, fb, features, clf, reg, calibrated, exp, gap, comparison, demo=False, path=ROOT / "docs/data.json"):
    order = plots.genre_rates(df)  # lowest hit rate first
    column = {g: i for i, g in enumerate(order.index)}
    points = [[column[next(g for g in gs if g in column)], round(float(s), 1), int(y)]
              for gs, s, y in zip(df["genres"], df["imdb_score"], df["release_year"]) if any(g in column for g in gs)]
    auc = exp["auc"].astype(float)
    lgbm, base = comparison.loc["LightGBM"], comparison.loc["Logistic / Ridge (baseline)"]
    even = gap[0] <= 0 <= gap[1]
    time_row = next(i for i in exp.index if i.startswith("Time split:"))
    data = {
        "meta": {"demo": demo, "features": list(features), "genres": fb.genres, "ratings": fb.ratings,
                 "hit_rate": float(df["hit"].mean()),
                 # newcomers, familiar faces, regulars: quantiles of star_power in the data
                 "star_levels": [1.0, *(float(v) for v in np.quantile(df["star_power"].dropna(), [0.6, 0.95]))]},
        "model": {"classifier": trees(clf), "regressor": trees(reg), "calibration": {"slope": calibrated.slope, "intercept": calibrated.intercept}},
        "catalogue": {"genres": [{"name": g, "rate": float(r)} for g, r in order["rate"].items()], "points": points},
        "checks": [
            {"label": "Fair test on held-out titles", "auc": auc["Clean model (random split)"]},
            {"label": "Trained on older titles, tested on the newest", "auc": auc[time_row]},
            {"label": "Cheating: also shown votes and audience scores", "auc": auc["Leaky: + votes, TMDB score, popularity"], "cheat": True},
        ],
        "versus": (f"On the fair test LightGBM scores F1 {lgbm['f1']:.2f} and plain logistic regression {base['f1']:.2f}. "
                   + ("The gap is within chance." if even else "The gap is larger than chance would explain.")),
    }
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return path
