import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from data import make_applications
from scorecard import Scorecard, psi

df = make_applications()
X, y = df.drop(columns="default"), df["default"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)

sc = Scorecard().fit(X_tr, y_tr)
iv = pd.Series(sc.binner.iv_).sort_values(ascending=False)
print("Information value:\n", iv.round(3), "\n")

s_te = sc.score(X_te)
auc = roc_auc_score(y_te, -s_te)
fpr, tpr, _ = roc_curve(y_te, -s_te)
print(f"default rate {y.mean():.2%} | test AUC {auc:.3f} | KS {np.max(tpr - fpr):.3f}")
print(f"score range {s_te.min():.0f} - {s_te.max():.0f}, mean {s_te.mean():.0f}\n")

pt = sc.points_table()
print(pt.to_string(index=False), "\n")

later = make_applications(n=15_000, seed=99, drift=True)
print(f"PSI, test vs same-distribution sample: {psi(sc.score(X_tr), s_te):.3f}")
print(f"PSI, train vs drifted applicants:      {psi(sc.score(X_tr), sc.score(later.drop(columns='default'))):.3f}")

bands = pd.qcut(s_te, 10)
bad = y_te.groupby(bands, observed=True).mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 11), bad.values[::-1] * 100)
ax.set_xlabel("score band (1 = lowest scores)"); ax.set_ylabel("bad rate (%)")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/bad_rate_by_band.png", dpi=130)
