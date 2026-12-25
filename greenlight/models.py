"""Models, tuning and metrics. The test set is never used to choose settings."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SETTINGS = [
    dict(n_estimators=150, max_depth=3, learning_rate=0.05),
    dict(n_estimators=300, max_depth=5, learning_rate=0.05),
    dict(n_estimators=300, max_depth=7, learning_rate=0.03),
    dict(n_estimators=600, max_depth=5, learning_rate=0.02),
    dict(n_estimators=600, max_depth=-1, learning_rate=0.05),
]
COMMON = dict(random_state=SEED, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def split(df):
    """One 80/20 split, shared by every model."""
    return train_test_split(df.index, test_size=0.20, random_state=SEED, stratify=df["hit"])


def class_weight(y):
    return "balanced" if y.mean() < 0.40 else None


def logistic(weight):
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight=weight, max_iter=2000))


def ridge():
    return make_pipeline(StandardScaler(), Ridge())


def lgbm_classifier(params, weight):
    return lgb.LGBMClassifier(**params, **COMMON, class_weight=weight)


def lgbm_regressor(params):
    return lgb.LGBMRegressor(**params, **COMMON)


class Calibrated:
    """Platt scaling: a logistic curve on the model's out-of-fold log-odds, so 70% should mean 70%."""

    def __init__(self, clf):
        self.clf = clf

    def fit(self, X, y):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        raw = cross_val_predict(self.clf, X, y, cv=cv, method="predict_proba")[:, 1]
        curve = LogisticRegression(C=1e6).fit(np.log(raw / (1 - raw)).reshape(-1, 1), y)
        self.slope, self.intercept = float(curve.coef_[0, 0]), float(curve.intercept_[0])
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(self.slope * self.clf.predict_proba(X, raw_score=True) + self.intercept)))
        return np.column_stack([1 - p, p])


def tune(X, y, score, weight):
    """5-fold CV on the training set. Returns (best classifier, best regressor, table)."""
    skf, kf = StratifiedKFold(5, shuffle=True, random_state=SEED), KFold(5, shuffle=True, random_state=SEED)
    table = pd.DataFrame([{
        **s,
        "cv_f1": cross_val_score(lgbm_classifier(s, weight), X, y, scoring="f1", cv=skf).mean(),
        "cv_mae": -cross_val_score(lgbm_regressor(s), X, score, scoring="neg_mean_absolute_error", cv=kf).mean(),
    } for s in SETTINGS])
    return SETTINGS[table["cv_f1"].idxmax()], SETTINGS[table["cv_mae"].idxmin()], table


def metrics(y, pred, proba):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, proba))


def evaluate(model, X, y):
    return metrics(y, model.predict(X), model.predict_proba(X)[:, 1])


def bootstrap_f1_gap(y, pred_a, pred_b, n=2000):
    """95% interval of F1(a) - F1(b) when the test titles are resampled."""
    rng, y, a, b = np.random.default_rng(SEED), np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)

    def f1(t, p):
        return 2 * (t & p).sum() / max(t.sum() + p.sum(), 1)

    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        gaps.append(f1(y[i], a[i]) - f1(y[i], b[i]))
    return [float(v) for v in np.percentile(gaps, [2.5, 97.5])]
