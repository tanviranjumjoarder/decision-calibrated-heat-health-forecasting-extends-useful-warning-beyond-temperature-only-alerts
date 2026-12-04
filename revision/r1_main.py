"""Revision analysis 1: prospective (leakage-free) re-evaluation of the GB health alert,
stronger temperature-based benchmarks, epidemiological/ML comparators with training-only
tuning, and decision curves with uncertainty.

Run: python revision/r1_main.py   (CPU, a few minutes)
"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
import itertools
from common import *

np.random.seed(SEED)
TUNE_LOG = []


class Tuned(ClassifierMixin, BaseEstimator):
    """Grid search with inner time-ordered CV on the training rows only (log-loss)."""
    def __init__(self, est, grid, name="", inner=3):
        self.est, self.grid, self.name, self.inner = est, grid, name, inner

    def fit(self, X, y):
        y = np.asarray(y); keys = list(self.grid); best, best_s = None, np.inf
        for combo in itertools.product(*[self.grid[k] for k in keys]):
            prm = dict(zip(keys, combo)); sc = []
            for a, b in TimeSeriesSplit(self.inner).split(X):
                if len(np.unique(y[a])) < 2: continue
                m = clone(self.est).set_params(**prm).fit(X.iloc[a], y[a])
                sc.append(log_loss(y[b], m.predict_proba(X.iloc[b])[:, 1], labels=[0, 1]))
            if sc and np.mean(sc) < best_s: best_s, best = np.mean(sc), prm
        self.best_params_ = best or {}
        TUNE_LOG.append(dict(model=self.name, n=len(y), events=int(y.sum()), **{k: v for k, v in self.best_params_.items()}))
        self.model_ = clone(self.est).set_params(**self.best_params_).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


C_GRID = {"m__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
GBM_GRID = {"m__max_depth": [1, 2, 3], "m__n_estimators": [50, 100, 200], "m__learning_rate": [0.01, 0.05, 0.1]}

# --- DLNM-style cross-basis (lags 0-7 of daily max temperature, hinge spline at 3 knots) ---
kn = [P["cet_max"].quantile(q) for q in (0.5, 0.75, 0.9)]
CB = []
for L in range(8):
    x = P["cet_max"].shift(L)
    P[f"cb{L}_lin"] = x; CB.append(f"cb{L}_lin")
    for j, k in enumerate(kn):
        P[f"cb{L}_h{j}"] = (x - k).clip(lower=0); CB.append(f"cb{L}_h{j}")
MM = M.merge(P[["date"] + CB], on="date", how="left")

GAM_COLS = ["cet_max_lag1", "cet_mean_lag1", "heat_cum3", "heat_cum7"]


def gam_est():
    pre = ColumnTransformer([("sp", Pipeline([("i", SimpleImputer(strategy="median")),
                                              ("b", SplineTransformer(n_knots=4, degree=3))]), GAM_COLS),
                             ("ss", SimpleImputer(strategy="median"), ["sin_doy", "cos_doy"])])
    return Pipeline([("pre", pre), ("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000, C=0.5))])


def gbm_est():
    return Pipeline([("i", SimpleImputer(strategy="median")),
                     ("m", GradientBoostingClassifier(random_state=SEED, subsample=1.0))])


MODELS = {
    # name: (data, features, estimator factory)
    "Proposed (full, C=0.5)": (M, FEATS, lambda: base_logistic(0.5)),
    "Temp-only: lagged Tmax": (M, TMAX_LAGS, lambda: base_logistic(0.5)),
    "Temp-only: Tmax + cumulative heat": (M, CUMHEAT, lambda: base_logistic(0.5)),
    "Temp-only: all temperature features": (M, TEMP_STRONG, lambda: base_logistic(0.5)),
    "Proposed, C tuned": (M, FEATS, lambda: Tuned(base_logistic(), C_GRID, "logistic_C")),
    "GAM-style spline logistic": (M, GAM_COLS + ["sin_doy", "cos_doy"], lambda: Tuned(gam_est(), C_GRID, "gam_C")),
    "DLNM-style cross-basis": (MM, CB, lambda: Tuned(base_logistic(), C_GRID, "dlnm_C")),
    "Gradient boosting, tuned": (M, FEATS, lambda: Tuned(gbm_est(), GBM_GRID, "gbm")),
    "Seasonality only (sin/cos day-of-year)": (M, ["sin_doy", "cos_doy"], lambda: base_logistic(0.5)),
    "Autoregressive (lagged ED excess)": (M, SETS["ar_only"], lambda: base_logistic(0.5)),
    "Proposed + autoregressive": (M, SETS["full_ar"], lambda: base_logistic(0.5)),
}
PRIMARY = "Proposed (full, C=0.5)"

perf, dnb_rows, metas, preds = [], [], [], {}
for L in LEADS:
    for name, (df, feats, fac) in MODELS.items():
        y, p_, f_, d_, meta = prospective_oof(df, feats, L, make_est=fac, hist=M, return_meta=True)
        preds[(name, L)] = (y, p_, d_)
        s = summarise(y, p_); s.update(model=name, lead=L); perf.append(s)
        if name == PRIMARY:
            meta["lead"] = L; metas.append(meta)
        print(f"L={L} {name:40s} AUPRC={s['AUPRC']:.3f} [{s['AUPRC_lo']:.3f},{s['AUPRC_hi']:.3f}] NB={s['NB']:+.4f} slope={s['cal_slope']}")
    # paired net-benefit differences: proposed minus each comparator
    yA, pA, dA = preds[(PRIMARY, L)]
    for name in MODELS:
        if name == PRIMARY: continue
        yB, pB, dB = preds[(name, L)]
        r = paired_dnb(yA, pA, dA, yB, pB, dB); r.update(lead=L, comparator=name); dnb_rows.append(r)
    # deterministic temperature-trigger rules (no model, no calibration)
    tA = pd.DataFrame({"date": dA, "y": yA}).merge(M[["date", "cet_max", "heatwave_flag", "heat_cum3"]], on="date")
    for rname, alert in {"Rule: Tmax(t) >= 25 C": tA["cet_max"] >= 25, "Rule: Tmax(t) >= 27 C": tA["cet_max"] >= 27,
                         "Rule: heatwave flag (3 d >= 25 C)": tA["heatwave_flag"] == 1}.items():
        y = tA["y"].values; al = alert.values
        obs = nb(yA, pA) - nb_rule(y, al)
        lo, hi = boot_stat(lambda i: nb(yA[i], pA[i]) - nb_rule(y[i], al[i]), len(y))
        blo, bhi = boot_stat(lambda i: nb(yA[i], pA[i]) - nb_rule(y[i], al[i]), len(y), block=14)
        dnb_rows.append(dict(lead=L, comparator=rname, n=len(y), events=int(y.sum()), dNB=round(obs, 4),
                             lo=round(lo, 4), hi=round(hi, 4), blk_lo=round(blo, 4), blk_hi=round(bhi, 4),
                             TP_A=int(((pA >= PT) & (yA == 1)).sum()), FP_A=int(((pA >= PT) & (yA == 0)).sum()),
                             TP_B=int((al & (y == 1)).sum()), FP_B=int((al & (y == 0)).sum())))
        perf.append(dict(model=rname, lead=L, n=len(y), events=int(y.sum()), base=round(y.mean(), 3),
                         NB=round(nb_rule(y, al), 4)))

perf = pd.DataFrame(perf); dnb = pd.DataFrame(dnb_rows); metas = pd.concat(metas)
save(perf, "R1_model_performance.csv"); save(dnb, "R1_netbenefit_differences.csv")
save(metas, "R1_fold_origins_thresholds.csv"); save(pd.DataFrame(TUNE_LOG), "R1_tuning_log.csv")

# --- decision curves with bootstrap bands, all leads ---
grid = np.round(np.arange(0.03, 0.41, 0.01), 2); dc = []
for L in LEADS:
    for name in [PRIMARY, "Temp-only: lagged Tmax", "Temp-only: all temperature features",
                 "Temp-only: Tmax + cumulative heat", "Gradient boosting, tuned"]:
        y, p_, _ = preds[(name, L)]
        for t in grid:
            lo, hi = boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=500)
            dc.append(dict(lead=L, model=name, pt=t, NB=nb(y, p_, t), lo=lo, hi=hi))
    y, _, _ = preds[(PRIMARY, L)]; b = y.mean()
    for t in grid: dc.append(dict(lead=L, model="Treat all", pt=t, NB=b-(1-b)*t/(1-t), lo=np.nan, hi=np.nan))
save(pd.DataFrame(dc), "R1_decision_curves.csv")

# --- save pooled OOF predictions for figures / reproducibility ---
rows = []
for (name, L), (y, p_, d_) in preds.items():
    rows += [dict(model=name, lead=L, date=str(pd.Timestamp(x).date()), y=int(a), p=float(b)) for a, b, x in zip(y, p_, d_)]
save(pd.DataFrame(rows), "R1_oof_predictions.csv")

# --- original (retrospective) protocol reproduced for transparency ---
orig = []
for L in LEADS:
    y1, p1, _, d1 = prospective_oof(M, FEATS, L, calib="platt_cv3", threshold_mode="full")
    y2, p2, _, d2 = prospective_oof(M, TMAX_LAGS, L, calib="platt_cv3", threshold_mode="full")
    pt = min(max(float(y1.mean()), 0.06), 0.35)
    orig.append(dict(lead=L, protocol="original (full-sample threshold, test base-rate p_t)",
                     pt=round(pt, 3), **{k: v for k, v in paired_dnb(y1, p1, d1, y2, p2, d2, pt=pt).items() if k in ("dNB", "lo", "hi", "n", "events")}))
save(pd.DataFrame(orig), "R1_original_protocol_check.csv")
print(pd.DataFrame(orig))
print(dnb[dnb.lead == 7][["comparator", "dNB", "lo", "hi", "blk_lo", "blk_hi", "TP_A", "FP_A", "TP_B", "FP_B"]].to_string())
