"""Revision analysis 8 (descriptive): what the logistic alert relies on.

Two complementary views, neither of which is a causal analysis:
 (a) per outer fold, the coefficients of one uncalibrated logistic refit on all training pairs of
     that fold (protocol of common.py: origin-specific threshold, 7-day publication delay). These
     are descriptive refits: the evaluated predictions of r1_main.py come from the average of three
     sigmoid-calibrated sub-models fitted by cross-fitting within the training window, whose
     coefficients are not extracted here;
 (b) a separate descriptive final fit on all supervised pairs of the analysis period at each
     lead (n pairs below; fewer than 233 days because each pair needs its target day), with the
     red-day threshold from the full sample. Coefficients are per one standard deviation of the
     predictor in the full sample (a FIXED reference SD); the 14-day calendar-aware block
     bootstrap refits the model on raw predictors and re-expresses each refit on that same SD.
Temperature predictors are strongly correlated, so individual coefficients are not separately
identified; the seasonal harmonics are interpreted only as timing within the warm season.

Run: python revision/r8_coefficients.py
"""
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import *

rows, fold_rows = [], []
for L in LEADS:
    # (a) uncalibrated refits on each outer fold's training pairs (not the calibrated sub-models of R1)
    d = make_sup(M, FEATS, L)
    for fi, (a_i, b_i) in enumerate(folds_rolling(d)):
        b = d.iloc[b_i]; origin = b["date"].min(); avail = origin - pd.Timedelta(days=DELAY)
        a = d.iloc[a_i]; a = a[a["y_date"] <= avail]
        thr = M.loc[M["date"] <= avail, "ed_excess"].quantile(0.90)
        ya = (a["y_val"] >= thr).astype(int).values
        if ya.sum() < 2: continue
        est = base_logistic(0.5).fit(a[FEATS], ya)
        for f, c in zip(FEATS, est.named_steps["m"].coef_[0]):
            fold_rows.append(dict(lead=L, fold=fi, origin=origin.date(), n_train=len(a), events=int(ya.sum()), predictor=f, coef_per_train_sd=round(c, 3)))
    # (b) descriptive final fit with a fixed reference SD
    thr = np.quantile(M["ed_excess"].dropna(), 0.90)
    X, y, dd = d[FEATS], (d["y_val"] >= thr).astype(int).values, d["date"].values
    sd_ref = X.std().values
    def fit_raw(Xs, ys):
        pipe = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000, C=0.5))]).fit(Xs, ys)
        sc = pipe.named_steps["s"].scale_
        return pipe.named_steps["m"].coef_[0] / sc  # per raw unit
    raw = fit_raw(X, y)
    boots = []
    for idx in boot_idx(len(y), B=1000, block=BLOCK_GB, dates=dd):
        if y[idx].sum() < 2: continue
        boots.append(fit_raw(X.iloc[idx], y[idx]))
    boots = np.array(boots) * sd_ref
    lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    for f, b_, l, h, s_ in zip(FEATS, raw*sd_ref, lo, hi, sd_ref):
        rows.append(dict(lead=L, predictor=f, coef_per_sd=round(b_, 3), lo=round(l, 3), hi=round(h, 3), OR_per_sd=round(np.exp(b_), 2),
                         reference_sd=round(s_, 3), n_pairs=len(y), events=int(y.sum()), bootstrap_refits=len(boots)))
out = pd.DataFrame(rows); save(out, "R8_coefficients.csv")
fo = pd.DataFrame(fold_rows); save(fo, "R8_fold_coefficients.csv")
top = out.assign(a=out.coef_per_sd.abs()).sort_values(["lead", "a"], ascending=[True, False]).groupby("lead").head(5)
print(top.drop(columns="a").to_string(index=False))
print(fo[fo.predictor.isin(["sin_doy", "cos_doy", "heat_cum3"])].pivot_table(index=["lead", "fold"], columns="predictor", values="coef_per_train_sd").round(2))
