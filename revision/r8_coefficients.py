"""Revision analysis 8: interpretation of the proposed model through its own coefficients.

The proposed alert is a regularised logistic regression on standardised predictors, so it is
interpretable directly; the gradient-boosting/SHAP surrogate of the original submission is not
needed. This script fits the final (deployment) model on all 233 warm-season days at each lead,
with the red-day threshold from the full sample (a deployment model, not an evaluation), and
reports standardised coefficients and odds ratios per standard deviation with 14-day
moving-block bootstrap 95% intervals.

Run: python revision/r8_coefficients.py
"""
import numpy as np, pandas as pd
from common import *

thr = np.quantile(M["ed_excess"].dropna(), 0.90)
rows = []
for L in LEADS:
    d = make_sup(M, FEATS, L)
    X, y = d[FEATS], (d["y_val"] >= thr).astype(int).values
    est = base_logistic(0.5).fit(X, y)
    coef = est.named_steps["m"].coef_[0]
    boots = []
    for idx in boot_idx(len(y), B=1000, block=14):
        if y[idx].sum() < 2:
            continue
        boots.append(base_logistic(0.5).fit(X.iloc[idx], y[idx]).named_steps["m"].coef_[0])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    for f, b, l, h in zip(FEATS, coef, lo, hi):
        rows.append(dict(lead=L, predictor=f, coef_per_sd=round(b, 3), lo=round(l, 3), hi=round(h, 3),
                         OR_per_sd=round(np.exp(b), 2), n=len(y), events=int(y.sum())))
out = pd.DataFrame(rows)
save(out, "R8_coefficients.csv")
top = out.assign(a=out.coef_per_sd.abs()).sort_values(["lead", "a"], ascending=[True, False]).groupby("lead").head(5)
print(top.drop(columns="a").to_string(index=False))
