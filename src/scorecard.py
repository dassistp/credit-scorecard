"""Weight-of-evidence scorecard: binning, WoE/IV, logistic fit, points scaling, PSI."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 0.5  # smoothing to avoid log(0)


class Binner:
    """Quantile bins for numeric columns, one bin per level for categoricals, own bin for NaN."""

    def __init__(self, n_bins=6):
        self.n_bins = n_bins
        self.edges = {}
        self.woe_ = {}
        self.iv_ = {}

    def _assign(self, col, s):
        if col in self.edges:
            b = pd.cut(s, self.edges[col], include_lowest=True).astype(object)
            b = b.where(s.notna(), "missing")
            return b.astype(str)
        return s.fillna("missing").astype(str)

    def fit(self, X, y):
        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
                q = np.unique(np.nanquantile(s, np.linspace(0, 1, self.n_bins + 1)))
                q[0], q[-1] = -np.inf, np.inf
                self.edges[col] = q
            b = self._assign(col, s)
            t = pd.crosstab(b, y).reindex(columns=[0, 1], fill_value=0) + EPS
            dist_good, dist_bad = t[0] / t[0].sum(), t[1] / t[1].sum()
            woe = np.log(dist_good / dist_bad)
            self.woe_[col] = woe.to_dict()
            self.iv_[col] = float(((dist_good - dist_bad) * woe).sum())
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for col in X.columns:
            b = self._assign(col, X[col])
            out[col] = b.map(self.woe_[col]).fillna(0.0)
        return out


class Scorecard:
    def __init__(self, base_score=600, base_odds=50, pdo=20, n_bins=6):
        self.base_score, self.base_odds, self.pdo = base_score, base_odds, pdo
        self.binner = Binner(n_bins)
        self.model = LogisticRegression(max_iter=1000)
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, X, y, features=None):
        self.binner.fit(X, y)
        self.features = features or list(X.columns)
        W = self.binner.transform(X[self.features])
        self.model.fit(W, y)
        return self

    def predict_proba(self, X):
        W = self.binner.transform(X[self.features])
        return self.model.predict_proba(W)[:, 1]

    def score(self, X):
        """Higher score = lower risk. Odds are good:bad."""
        W = self.binner.transform(X[self.features])
        logit_bad = self.model.decision_function(W)
        return self.offset - self.factor * logit_bad

    def points_table(self):
        """Points per bin: the scorecard a credit analyst would read."""
        n = len(self.features)
        rows = []
        for col, coef in zip(self.features, self.model.coef_[0]):
            for b, woe in self.binner.woe_[col].items():
                pts = -(coef * woe) * self.factor + (self.offset - self.factor * self.model.intercept_[0]) / n
                rows.append((col, b, round(woe, 3), round(pts)))
        return pd.DataFrame(rows, columns=["feature", "bin", "woe", "points"])


def psi(expected, actual, bins=10):
    """Population stability index of a score between two samples."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
