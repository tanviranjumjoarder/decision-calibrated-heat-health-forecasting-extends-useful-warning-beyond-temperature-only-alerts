"""Comparator estimators shared by R1 and R10 (tuned logistic, GAM-style, DLNM-style, GBM)."""
import itertools
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from common import CTX, SEED, SEASON, CLIM_REF, purged_time_splits, base_logistic

TUNE_LOG = []
INNER_LOG = []  # one row per inner split of every search: sizes, events and why a split was not used
_SUBFIT = {"n": 0}


class Tuned(ClassifierMixin, BaseEstimator):
    """Grid search scored by log-loss with purged inner rolling-origin CV on the training rows
    only (X.index carries the origin dates). By default inner labels use the outer fold's threshold,
    which is itself fixed from information published by the outer origin. With CTX["inner_thr"]
    (sensitivity analysis) each inner split is relabelled with the q-quantile of the outcomes published
    by its own validation origin, so the inner validation mimics an evolving threshold."""
    def __init__(self, est, grid, name="", inner=3):
        self.est, self.grid, self.name, self.inner = est, grid, name, inner

    def fit(self, X, y):
        y = np.asarray(y); keys = list(self.grid); best, best_s = None, np.inf
        splits = purged_time_splits(X.index, self.inner)
        # An inner split is used only when its purged training part has at least 10 pairs and both classes;
        # a validation part without a red day is scored with labels=[0, 1]. The default is used when no split remains.
        usable_k = [k for k, (a, b) in enumerate(splits) if len(a) >= 10 and len(np.unique(y[a])) > 1]
        usable = [splits[k] for k in usable_k]
        labels = {}
        if not CTX.get("inner_thr"):
            for k, (a, b) in enumerate(splits):
                reason = "" if k in usable_k else ("training part < 10 pairs" if len(a) < 10 else "training part has one class")
                INNER_LOG.append(dict(model=self.name, tag=CTX.get("tag", ""), lead=CTX.get("lead"), outer_fold=CTX.get("fold"),
                                      subfit=_SUBFIT["n"] + 1, split=k, n_train=len(a), n_val=len(b), train_events=int(y[a].sum()),
                                      val_events=int(y[b].sum()), used=reason == "", reason=reason))
        if CTX.get("inner_thr"):
            yv = CTX["yval"].reindex(X.index).to_numpy(); H = CTX["hist"]; usable = []
            for a, b in splits:
                v0 = X.index[b].min() - pd.Timedelta(days=CTX.get("delay", 7))
                h = H.loc[H["date"] <= v0, "v"]
                if len(h) < 10 or len(a) < 10:
                    continue
                thr = h.quantile(CTX.get("q", 0.9)); ya, yb = (yv[a] >= thr).astype(int), (yv[b] >= thr).astype(int)
                if len(np.unique(ya)) > 1:
                    usable.append((a, b)); labels[(a[0], b[0])] = (ya, yb)
        for combo in itertools.product(*[self.grid[k] for k in keys]):
            prm = dict(zip(keys, combo)); sc = []
            for a, b in usable:
                ya, yb = labels.get((a[0], b[0]), (y[a], y[b]))
                m = clone(self.est).set_params(**prm).fit(X.iloc[a], ya)
                sc.append(log_loss(yb, m.predict_proba(X.iloc[b])[:, 1], labels=[0, 1]))
            if sc and np.mean(sc) < best_s: best_s, best = np.mean(sc), prm
        self.best_params_ = best or {}
        _SUBFIT["n"] += 1
        TUNE_LOG.append(dict(model=self.name, tag=CTX.get("tag", ""), lead=CTX.get("lead"), outer_fold=CTX.get("fold"),
                             subfit=_SUBFIT["n"], n=len(y), events=int(y.sum()), inner_splits_used=len(usable),
                             inner_logloss=round(best_s, 4) if np.isfinite(best_s) else np.nan,
                             default_used=best is None, inner_thr=bool(CTX.get("inner_thr")), **{k: v for k, v in self.best_params_.items()}))
        self.model_ = clone(self.est).set_params(**self.best_params_).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


C_GRID = {"m__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
GBM_GRID = {"m__max_depth": [1, 2, 3], "m__n_estimators": [50, 100, 200], "m__learning_rate": [0.01, 0.05, 0.1]}
GAM_COLS = ["cet_max_lag1", "cet_mean_lag1", "heat_cum3", "heat_cum7"]
KNOTS = [float(CLIM_REF.quantile(q)) for q in (0.5, 0.75, 0.9)]


def add_crossbasis(P):
    """DLNM-style lagged-temperature terms: Tmax at lags 0-7 plus hinges at the 50th/75th/90th
    percentiles of warm-season HadCET Tmax 1991-2020 (fixed a priori, no study-period data)."""
    P = P.copy(); cb = []
    for L in range(8):
        x = P["cet_max"].shift(L)
        P[f"cb{L}_lin"] = x; cb.append(f"cb{L}_lin")
        for j, k in enumerate(KNOTS):
            P[f"cb{L}_h{j}"] = (x - k).clip(lower=0); cb.append(f"cb{L}_h{j}")
    return P, cb


def gam_est(extra=()):
    """GAM-style spline logistic; `extra` columns (e.g. archived forecast features) also get splines."""
    pre = ColumnTransformer([("sp", Pipeline([("i", SimpleImputer(strategy="median")),
                                              ("b", SplineTransformer(n_knots=4, degree=3))]), GAM_COLS + list(extra)),
                             ("ss", SimpleImputer(strategy="median"), SEASON)])
    return Pipeline([("pre", pre), ("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000, C=0.5))])


def gbm_est():
    return Pipeline([("i", SimpleImputer(strategy="median")),
                     ("m", GradientBoostingClassifier(random_state=SEED, subsample=1.0))])
