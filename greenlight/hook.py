"""Bonus: does an LLM's 'hook strength' score of the synopsis help?"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from . import models as M
from .data import DATA, REPORTS, load
from .features import FeatureBuilder, add_people

PROMPT = ("Rate how strongly this plot synopsis makes a viewer want to watch, from 1 (dull) "
          "to 10 (must-watch). Reply with only the number.\n\nSynopsis: {}")


def hide_title(description, title):
    """The title is never sent. If the synopsis repeats it, mask it too."""
    return re.sub(re.escape(str(title)), "[TITLE]", description, flags=re.I) if len(str(title)) > 3 else description


def parse(reply):
    m = re.search(r"\b(10|[1-9])\b", reply)
    return float(m.group(1)) if m else np.nan


def local_llm(name="Qwen/Qwen2.5-0.5B-Instruct"):
    """A small open model on the CPU. No API key needed."""
    from transformers import pipeline

    chat = pipeline("text-generation", model=name, device="cpu")
    return lambda prompt: chat([{"role": "user", "content": prompt}], max_new_tokens=5, do_sample=False)[0]["generated_text"][-1]["content"]


def run(ask=None, folder=DATA, n=500, cache=None):
    df, titles, credits = load(folder)
    df = add_people(df, credits, titles)
    X, y = FeatureBuilder().fit(df).transform(df), df["hit"]
    tr, te = M.split(df)
    has_text = df["description"].fillna("").str.len() > 20
    # 80/20 as in the main split, so no test title ever moves into training
    pick = lambda idx, k: df.loc[idx][has_text[idx]].sample(k, random_state=M.SEED).index
    a, b = pick(tr, int(n * 0.8)), pick(te, n - int(n * 0.8))
    sample = df.loc[a.append(b)]

    cache = cache or DATA / "hook_scores.csv"
    if cache.exists():
        hook = pd.read_csv(cache, index_col="id")["hook_score"].reindex(sample["id"])
    else:
        ask = ask or local_llm()
        replies = []
        for i, (d, t) in enumerate(zip(sample["description"], sample["title"]), 1):
            replies.append(parse(ask(PROMPT.format(hide_title(d, t)))))
            if i % 50 == 0:
                print(f"scored {i}/{len(sample)}")
        hook = pd.Series(replies, index=sample["id"], name="hook_score")
        hook.to_csv(cache)
    hook = pd.Series(hook.values, index=sample.index)
    failed = int(hook.isna().sum())
    X0 = X.loc[sample.index]
    X1 = X0.assign(hook_score=hook.fillna(hook[a].median()))

    best = json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))["best_classifier"]
    w = M.class_weight(y)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=M.SEED)
    out = {"titles": len(sample), "unparsed_replies": failed,
           "hook_mean_hits": float(hook[y[sample.index] == 1].mean()),
           "hook_mean_non_hits": float(hook[y[sample.index] == 0].mean())}
    folds = {}
    for name, D in {"without": X0, "with": X1}.items():
        m = M.lgbm_classifier(best, w).fit(D.loc[a], y[a])
        out[f"test_f1_{name}"] = float(f1_score(y[b], m.predict(D.loc[b])))
        folds[name] = cross_val_score(M.lgbm_classifier(best, w), D, y[sample.index], scoring="f1", cv=cv)
        out[f"cv_f1_{name}"] = float(folds[name].mean())
    diff = folds["with"] - folds["without"]
    out["cv_f1_gain"], out["cv_f1_gain_sd"] = float(diff.mean()), float(diff.std())
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "hook_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out
