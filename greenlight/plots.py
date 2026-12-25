"""All report figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay

from .data import REPORTS

BLUE, ORANGE, GREY = "#1f5fbf", "#e07b39", "#9aa3af"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})


def save(fig, name):
    out = REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160)
    plt.close(fig)


def genre_rates(df, min_titles=30):
    g = df.explode("genres").dropna(subset=["genres"]).groupby("genres")["hit"].agg(rate="mean", n="size")
    return g[g["n"] >= min_titles].sort_values("rate")


def eda(df):
    share = df["hit"].value_counts(normalize=True).reindex([0, 1]) * 100
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar_label(ax.bar(["Not a hit (< 7.0)", "Hit (7.0+)"], share, color=[GREY, BLUE]), fmt="%.1f%%")
    ax.set(title="How many Netflix titles are hits?", ylabel="% of titles")
    save(fig, "1_hit_share")

    g = genre_rates(df)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    overall = df["hit"].mean() * 100
    ax.axvline(overall, color=ORANGE, ls="--", zorder=0, label=f"All titles: {overall:.0f}%")
    bars = ax.barh(g.index, g["rate"] * 100, color=BLUE)
    ax.bar_label(bars, labels=[f"{r:.0%} (n={n})" for r, n in zip(g["rate"], g["n"])], padding=3, fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set(title="Hit rate by genre", xlabel="% of titles that are hits", xlim=(0, g["rate"].max() * 125))
    ax.legend(loc="lower right", frameon=False)
    save(fig, "2_genre_hit_rate")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, t in zip(axes, ("MOVIE", "SHOW")):  # a show's runtime is per episode, so never mix them
        s = df[df["type"] == t]
        bp = ax.boxplot([s.loc[s["hit"] == h, "runtime"] for h in (0, 1)], widths=0.5, patch_artist=True,
                        showfliers=False, medianprops={"color": "black"})
        for box, c in zip(bp["boxes"], (GREY, BLUE)):
            box.set_facecolor(c)
        ax.set_xticks([1, 2], ["Not a hit", "Hit"])
        ax.set(title=t.title() + "s", ylabel="Runtime (minutes)")
    save(fig, "3_runtime")


def confusion(y, preds):
    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 3.6))
    for ax, (name, p) in zip(axes, preds.items()):
        ConfusionMatrixDisplay.from_predictions(y, p, display_labels=["Not hit", "Hit"], cmap="Blues",
                                                colorbar=False, ax=ax)
        ax.set_title(name)
    save(fig, "4_confusion")


def bars(series, title, xlabel, name, fmt="%.1f%%"):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(s) + 1.2))
    ax.bar_label(ax.barh(s.index, s, color=BLUE), fmt=fmt, padding=3)
    ax.set(title=title, xlabel=xlabel, xlim=(0, s.max() * 1.15))
    save(fig, name)


def shap_direction(contrib, X, top, name):
    """Beeswarm-style plot: each dot is a test title, colour is the feature value."""
    import numpy as np

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(top) + 1.2))
    for i, f in enumerate(reversed(top)):
        rank = X[f].rank(pct=True)
        dots = ax.scatter(contrib[f], i + rng.uniform(-0.28, 0.28, len(X)), c=rank, cmap="coolwarm", s=5,
                          alpha=0.6, vmin=0, vmax=1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(top)), list(reversed(top)))
    ax.set(title="What pushes a title towards 'hit'?", xlabel="SHAP value (right = more likely a hit)")
    bar = fig.colorbar(dots, ax=ax, ticks=[0.05, 0.95])
    bar.ax.set_yticklabels(["low value", "high value"])
    save(fig, name)


def calibration(y, curves):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Perfect")
    for (name, p), c in zip(curves.items(), (ORANGE, BLUE)):
        true, pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(pred, true, "o-", color=c, label=name)
    ax.set(title="Can the probability be trusted?", xlabel="Predicted probability", ylabel="Actual hit rate")
    ax.legend(frameon=False)
    save(fig, "7_calibration")
