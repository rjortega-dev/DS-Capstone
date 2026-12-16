import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import make_scorer

def metrics(y_true, y_pred):
    ape = (y_pred - y_true).abs() / y_true
    return {"MAE": (y_pred - y_true).abs().mean(),
            "MdAPE": ape.median(),
            "within20": (ape <= 0.20).mean(),
            "R2_log": r2_score(np.log(y_true), np.log(y_pred))}


def oof_predict(model, X, y, groups, n_splits=5):
    """Out-of-fold predictions with host-grouped CV, plus the per-fold metrics."""
    pred = pd.Series(np.nan, index=y.index)
    fold_rows = []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, groups=groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred.iloc[va] = m.predict(X.iloc[va])
        fold_rows.append(metrics(y.iloc[va], pred.iloc[va]))
    return pred, pd.DataFrame(fold_rows)


def segment_report(y, pred, long_stay):
    """Overall metrics plus short-stay (<28 nights) and long-stay (28+) segments."""
    out = {"all": {"n": len(y), **metrics(y, pred)}}
    for label, name in [(0.0, "short stay (<28 nights)"), (1.0, "long stay (28+ nights)")]:
        m = long_stay == label
        out[name] = {"n": int(m.sum()), **metrics(y[m], pred[m])}
    return pd.DataFrame(out).T

class MedianBaseline(BaseEstimator, RegressorMixin):
    """Predict the median price of the listing's neighborhood and room type."""

    def __init__(self, keys=("neighbourhood_cleansed", "room_type")):
        self.keys = keys

    def fit(self, X, y):
        keys = list(self.keys)
        d = X[keys].copy()
        d["y"] = np.asarray(y)
        self.by_key_ = d.groupby(keys)["y"].median()
        self.by_room_ = d.groupby(keys[1])["y"].median()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        keys = list(self.keys)
        idx = pd.MultiIndex.from_frame(X[keys])
        pred = pd.Series(self.by_key_.reindex(idx).values, index=X.index)
        pred = pred.fillna(X[keys[1]].map(self.by_room_)).fillna(self.global_)
        return pred.values

def _male(y, p):
    return float(np.mean(np.abs(np.log(np.asarray(p)) - np.log(np.asarray(y)))))

def _within20(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs(p - y) / y <= 0.20))

def _mdape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.median(np.abs(p - y) / y))

SCORING = {
    "neg_male": make_scorer(_male, greater_is_better=False),
    "neg_mae": "neg_mean_absolute_error",
    "neg_mdape": make_scorer(_mdape, greater_is_better=False),
    "within20": make_scorer(_within20),
}