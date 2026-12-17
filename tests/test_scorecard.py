import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.metrics import roc_auc_score
from data import make_applications
from scorecard import Scorecard, psi


def _fit():
    df = make_applications(n=20_000)
    X, y = df.drop(columns="default"), df["default"]
    return Scorecard().fit(X, y), X, y


def test_scores_rank_risk():
    sc, X, y = _fit()
    assert roc_auc_score(y, -sc.score(X)) > 0.7


def test_pdo_property():
    # Doubling the odds must add `pdo` points
    sc, X, _ = _fit()
    p = np.array([0.02, 0.01])  # odds good:bad ~ 49 and ~99
    odds = (1 - p) / p
    pts = sc.offset + sc.factor * np.log(odds)
    assert abs((pts[1] - pts[0]) - sc.pdo * np.log2(odds[1] / odds[0])) < 1e-9


def test_psi_zero_on_identical():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6
