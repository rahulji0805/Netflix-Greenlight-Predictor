"""Train, evaluate, explain, run the honesty experiments and write reports/."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error

from . import models as M, plots, site
from .data import REPORTS, ROOT, load
from .features import LEAKY, FeatureBuilder, add_people


def shap_values(clf, X):
    """Exact TreeSHAP values from LightGBM itself (log-odds). Last column is the base value."""
    raw = clf.booster_.predict(X, pred_contrib=True)
    return pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index)


def experiments(df, df_past, fb, tr, te, params, weight):
    """Same model and settings every time. Only the data or the split changes."""
    y, X, Xp = df["hit"], fb.transform(df), fb.transform(df_past)

    def run(X, tr, te):
        w = M.class_weight(y[tr])
        m = M.evaluate(M.lgbm_classifier(params, w).fit(X.loc[tr], y[tr]), X.loc[te], y[te])
        return {**m, "test_hit_rate": y[te].mean(), "test_titles": len(te)}

    leaky = X.join(df[LEAKY])
    order = df["release_year"]
    cut = int(order.quantile(0.80))
    # newest titles are the test set; people counts use earlier years only
    old, new = df.index[order < cut], df.index[order >= cut]
    out = {
        "Clean model (random split)": run(X, tr, te),
        "Leaky: + votes, TMDB score, popularity": run(leaky, tr, te),
        "Without title_age": run(X.drop(columns="title_age"), tr, te),
        "People counts from earlier years only": run(Xp, tr, te),
        f"Time split: train < {cut}, test {cut}+": run(Xp, old, new),
        f"Time split without title_age": run(Xp.drop(columns="title_age"), old, new),
    }
    return pd.DataFrame(out).T


def score_ideas(bundle, ideas):
    d = pd.DataFrame(ideas)
    d["release_year"] = 2022  # a brand-new title from the data's point of view
    X = bundle["features"].transform(d)
    d["hit_probability"] = bundle["calibrated"].predict_proba(X)[:, 1]
    d["predicted_imdb"] = bundle["regressor"].predict(X)
    return d, shap_values(bundle["classifier"], X)


def md_table(t, digits=3):
    t = t.reset_index()
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    rows = [list(map(str, t.columns)), ["---"] * t.shape[1]] + [[fmt(v) for v in r] for r in t.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def run(folder=None, update_readme=True, demo=False, site_path=ROOT / "docs/data.json"):
    df, titles, credits = load(folder) if folder else load()
    df_past = add_people(df, credits, titles, past_only=True)
    df = add_people(df, credits, titles)
    fb = FeatureBuilder().fit(df)
    X, y, score = fb.transform(df), df["hit"], df["imdb_score"]
    tr, te = M.split(df)
    weight = M.class_weight(y)
    print(f"{len(df)} titles, {X.shape[1]} features, hit rate {y.mean():.1%}")
    plots.eda(df)

    # --- models
    logit = M.logistic(weight).fit(X.loc[tr], y[tr])
    ridge = M.ridge().fit(X.loc[tr], score[tr])
    best_c, best_r, tuning = M.tune(X.loc[tr], y[tr], score[tr], weight)
    clf = M.lgbm_classifier(best_c, weight).fit(X.loc[tr], y[tr])
    reg = M.lgbm_regressor(best_r).fit(X.loc[tr], score[tr])
    # Balanced class weights inflate probabilities, so calibrate them for the website
    cal = M.Calibrated(clf).fit(X.loc[tr], y[tr])

    mae = lambda p: mean_absolute_error(score[te], p)
    nothing = np.zeros(len(te))
    comparison = pd.DataFrame({
        "Always 'not a hit' / average score": {**M.metrics(y[te], nothing, nothing), "MAE": mae(np.full(len(te), score[tr].mean()))},
        "Logistic / Ridge (baseline)": {**M.evaluate(logit, X.loc[te], y[te]), "MAE": mae(ridge.predict(X.loc[te]))},
        "LightGBM": {**M.evaluate(clf, X.loc[te], y[te]), "MAE": mae(reg.predict(X.loc[te]))},
    }).T
    preds = {"Logistic Regression": logit.predict(X.loc[te]), "LightGBM": clf.predict(X.loc[te])}
    gap = M.bootstrap_f1_gap(y[te], preds["LightGBM"], preds["Logistic Regression"])
    raw_p, cal_p = clf.predict_proba(X.loc[te])[:, 1], cal.predict_proba(X.loc[te])[:, 1]
    brier = {"raw": brier_score_loss(y[te], raw_p), "calibrated": brier_score_loss(y[te], cal_p)}

    # --- explanations
    gain = pd.Series(clf.booster_.feature_importance("gain"), index=X.columns)
    contrib = shap_values(clf, X.loc[te])
    top = list(contrib.abs().mean().sort_values(ascending=False).head(10).index)
    plots.confusion(y[te], preds)
    plots.bars((gain / gain.sum() * 100).nlargest(10), "Top 10 features (LightGBM)", "% of total gain", "5_top_features")
    plots.shap_direction(contrib, X.loc[te], top, "6_shap")
    plots.calibration(y[te], {f"Raw (Brier {brier['raw']:.3f})": raw_p, f"Calibrated (Brier {brier['calibrated']:.3f})": cal_p})

    # --- honesty checks and the greenlight test
    exp = experiments(df, df_past, fb, tr, te, best_c, weight)
    bundle = dict(features=fb, classifier=clf, calibrated=cal, regressor=reg)
    site.export(df, fb, X.columns, clf, reg, cal, exp, gap, comparison, demo, site_path)
    ideas, _ = score_ideas(bundle, json.loads((ROOT / "ideas.json").read_text(encoding="utf-8")))
    winner = ideas.loc[ideas["hit_probability"].idxmax(), "name"]

    genres = plots.genre_rates(df).sort_values("rate", ascending=False)
    result = dict(titles=len(df), dropped=len(titles) - len(df), features=X.shape[1], hit_rate=float(y.mean()),
                  best_classifier=best_c, best_regressor=best_r, f1_gap_vs_logistic_95ci=gap, brier=brier,
                  comparison=comparison.to_dict("index"), tuning=tuning.to_dict("records"),
                  experiments=exp.to_dict("index"), top_gain=(gain / gain.sum()).nlargest(10).to_dict(),
                  genre_hit_rates=genres.to_dict("index"),
                  type_hit_rates=df.groupby("type")["hit"].agg(["mean", "size"]).to_dict("index"),
                  rating_hit_rates=df.assign(r=df["age_certification"].fillna("Unknown")).groupby("r")["hit"].agg(["mean", "size"]).to_dict("index"),
                  ideas=ideas[["name", "hit_probability", "predicted_imdb"]].to_dict("records"), greenlight=winner)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    verdict = ("The interval includes 0, so the two models are **not clearly different** on this test set."
               if gap[0] <= 0 <= gap[1] else "The interval excludes 0, so the difference is unlikely to be luck.")
    text = "\n".join([
        f"{len(df):,} titles, {X.shape[1]} features, {y.mean():.1%} hits. Test set: {len(te):,} titles.", "",
        md_table(comparison.rename_axis("Model")), "",
        f"LightGBM F1 minus logistic F1, 95% bootstrap interval: [{gap[0]:+.3f}, {gap[1]:+.3f}]. {verdict}", "",
        "### Honesty checks", "", md_table(exp.assign(test_titles=exp["test_titles"].astype(int).astype(str)).rename_axis("Experiment")), "",
        "F1 depends on the test hit rate, so compare rows with different `test_hit_rate` by AUC.", "",
        "### Greenlight test", "", md_table(ideas[["name", "hit_probability", "predicted_imdb"]].set_index("name")), "",
        f"Greenlight: **{winner}**", "",
        "![Genres](reports/figures/2_genre_hit_rate.png)", "![SHAP](reports/figures/6_shap.png)",
    ])
    if update_readme:
        readme = ROOT / "README.md"
        head, rest = readme.read_text(encoding="utf-8").split("<!-- RESULTS -->")
        tail = rest.split("<!-- /RESULTS -->")[1]
        readme.write_text(f"{head}<!-- RESULTS -->\n{text}\n<!-- /RESULTS -->{tail}", encoding="utf-8")
    print(comparison.round(3).to_string(), "\n\n", exp.round(3).to_string(), sep="")
    print(f"\nF1 gap 95% interval: {gap}\nBrier: {brier}\nGreenlight: {winner}\nReports written to {REPORTS}")
    return result, bundle
