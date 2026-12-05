"""Revision analysis 9: benchmarks commonly used in heat-health modelling (Reviewer 2, comment 2).

Three models are evaluated with the same prospective folds, the same per-fold red-day threshold
(90th percentile of warm-season ED excess before the first test origin) and the same pooled
scoring as every other model in the revision:

1. Full count-based DLNM (Gasparrini 2010; Mistry & Gasparrini 2024 style). Negative-binomial
   regression of the daily ED count on a cross-basis of Tmax at lags 0-7 before the origin
   (exposure: linear + hinges at the 75th and 90th percentiles of warm-season HadCET Tmax
   1991-2020, fixed a priori; lag: quadratic polynomial), seasonal harmonics of the target day
   and log(UKHSA expected count) as offset. Exceedance probability is P(count >= expected + c_k)
   from the fitted negative-binomial predictive distribution. The UKHSA expected count of the
   TARGET day is not published at the origin, so the primary version uses the most recent
   published expected count for the same weekday (target day minus 7k days, k the smallest
   integer with that date <= origin - DELAY); the version using the target-day value is kept as
   an oracle sensitivity. Every fold logs convergence, dispersion and any Poisson fallback.
2. SARIMAX on the contiguous daily ED-excess series (all months before the origin), with exogenous
   Tmax and 7-day heat sum taken L days before the target (so known at the origin) and seasonal
   harmonics. ARIMA orders are chosen by AIC on the training data only from
   {(1,0,0),(1,0,1),(2,0,1)} x {no seasonal, (1,0,0)_7}. Parameters are frozen at the origin and
   forecasts use the series observed up to the origin minus the DELAY-day publication delay.
   Exceedance probability is 1 - Phi((c_k - mean)/sd) from the Gaussian forecast distribution.
3. LSTM classifier on the 14-day sequences of daily Tmax and Tmean ending at the origin plus the
   origin's seasonal harmonics (hidden size 8, weight decay, 5-seed ensemble), wrapped as a
   scikit-learn estimator so it receives exactly the same Platt calibration (3-fold, within
   training) as the logistic models.

Run: python revision/r9_classical_benchmarks.py
"""
import warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from common import *

warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.tsa.statespace.sarimax import SARIMAX
import torch

torch.set_num_threads(4)
Q = 0.90

# ---------------------------------------------------------------- shared columns
W = P[(P.date.dt.year.between(1991, 2020)) & P.date.dt.month.isin(WARM)].cet_max
K75, K90 = W.quantile(0.75), W.quantile(0.90)
X = P[["date"]].copy()
for j in range(8):
    X[f"tmax_l{j}"] = P["cet_max"].shift(j)
SEQ = []
for j in range(14):
    X[f"sx_{j}"] = P["cet_max"].shift(j); X[f"sm_{j}"] = P["cet_mean"].shift(j); SEQ += [f"sx_{j}", f"sm_{j}"]
X["count"] = P["ed_heat_count"]; X["base"] = P["ed_heat_baseline"]
X["doy"] = P["date"].dt.dayofyear
MX = M.merge(X, on="date", how="left")
TLAG = [f"tmax_l{j}" for j in range(8)]
LSTM_FEATS = SEQ + ["sin_doy", "cos_doy"]


FIT_LOG = []
SARIMAX_CANDIDATES = []


def folds_for(lead, feats):
    """Exactly the fold structure of prospective_oof (same rows, same origins, same thresholds)."""
    d = make_sup(MX, feats, lead)
    out = []
    for a_i, b_i in folds_rolling(d):
        b = d.iloc[b_i]; origin = b["date"].min(); avail = origin - pd.Timedelta(days=DELAY)
        a = d.iloc[a_i]; a = a[a["y_date"] <= avail]
        thr = M.loc[M.date <= avail, "ed_excess"].dropna().quantile(Q)
        ya = (a["y_val"] >= thr).astype(int).values; yb = (b["y_val"] >= thr).astype(int).values
        out.append((a, b, ya, yb, thr))
    return out


BASE = P.set_index("date")["ed_heat_baseline"]


def target_info(dates, lead):
    t = pd.DataFrame({"y_date": pd.to_datetime(dates) + pd.Timedelta(days=lead)})
    t = t.merge(P[["date", "ed_heat_count", "ed_heat_baseline", "sin_doy", "cos_doy"]],
                left_on="y_date", right_on="date", how="left")
    k = int(np.ceil((lead + DELAY)/7))  # same weekday, published by the origin
    t["baseline_published"] = BASE.reindex(t["y_date"] - pd.Timedelta(days=7*k)).values
    return t


# ---------------------------------------------------------------- 1. full DLNM (NB count model)
def crossbasis(df):
    T = df[TLAG].values  # n x 8 (lag 0..7 before origin)
    lags = np.arange(8); Lb = np.vstack([np.ones(8), lags/7, (lags/7)**2]).T  # 8 x 3
    cols = []
    for f in (lambda x: x, lambda x: np.clip(x-K75, 0, None), lambda x: np.clip(x-K90, 0, None)):
        cols.append(f(T) @ Lb)  # n x 3
    return np.hstack(cols)  # n x 9


def dlnm_design(df, lead, mu=None, sd=None):
    ti = target_info(df["date"].values, lead)
    Z = np.column_stack([crossbasis(df), ti["sin_doy"].values, ti["cos_doy"].values])
    if mu is None:
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
    Z = (Z - mu) / sd
    return sm.add_constant(Z, has_constant="add"), ti, mu, sd


def run_dlnm(lead, oracle_baseline=False):
    Y, Pp, D = [], [], []
    for fi, (a, b, ya, yb, thr) in enumerate(folds_for(lead, TLAG)):
        log = dict(model="DLNM" + (" (oracle baseline)" if oracle_baseline else ""), lead=lead, fold=fi, n_train=int(len(a)))
        Za, ta, mu, sd = dlnm_design(a, lead); Zb, tb, _, _ = dlnm_design(b, lead, mu, sd)
        ok = ta["ed_heat_count"].notna().values
        ya_c = ta["ed_heat_count"].values[ok]; off_a = np.log(ta["ed_heat_baseline"].values[ok])
        try:  # NB2: last parameter is the dispersion alpha; small ridge-like stabilisation via start params
            pois = sm.GLM(ya_c, Za[ok], family=sm.families.Poisson(), offset=off_a).fit_regularized(alpha=0.05, L1_wt=0)
            m = NegativeBinomial(ya_c, Za[ok], offset=off_a).fit(start_params=np.append(pois.params, 1.0),
                                                                   method="bfgs", maxiter=3000, disp=0)
            beta, alpha = m.params[:-1], float(m.params[-1])
            rv = m.mle_retvals or {}
            log.update(converged=bool(rv.get("converged", False)), fcalls=rv.get("fcalls"), gcalls=rv.get("gcalls"),
                       warnflag=rv.get("warnflag"))  # BFGS reports function/gradient calls, not an iteration count
            if not log["converged"]:
                raise ValueError("NB optimiser did not converge")
            if not (np.all(np.isfinite(beta)) and np.isfinite(alpha) and alpha > 0 and np.abs(beta).max() < 20):
                raise ValueError("unstable NB fit")
            log.update(family="negative binomial", alpha=round(alpha, 4), fallback="")
        except Exception as e:
            m = sm.GLM(ya_c, Za[ok], family=sm.families.Poisson(), offset=off_a).fit_regularized(alpha=0.05, L1_wt=0)
            beta, alpha = m.params, 1e-6
            log.update(family="penalised Poisson (fallback)", alpha=0.0, fallback=str(e))
        FIT_LOG.append(log)
        alpha = max(alpha, 1e-6)
        bb = tb["ed_heat_baseline"].values if oracle_baseline else tb["baseline_published"].values
        mu_b = np.exp(Zb @ beta + np.log(bb))
        need = np.ceil(bb + thr - 1e-9)  # count needed for excess >= thr (baseline as known at the origin)
        n_ = 1/alpha; p_ = n_/(n_ + mu_b)
        prob = stats.nbinom.sf(need - 1, n_, p_)
        Y += list(yb); Pp += list(prob); D += list(b["date"])
    return np.array(Y), np.clip(np.array(Pp), 1e-6, 1-1e-6), np.array(D)


# ---------------------------------------------------------------- 2. SARIMAX
SER = P.loc[(P.date >= "2024-07-10") & (P.date <= "2026-06-28"), ["date", "ed_excess", "cet_max", "heat_cum7", "sin_doy", "cos_doy"]].reset_index(drop=True)
SER_IDX = {d: i for i, d in enumerate(SER["date"])}


def sarimax_exog(lead):
    ex = pd.DataFrame({"tmax_L": SER["cet_max"].shift(lead), "hc7_L": SER["heat_cum7"].shift(lead),
                       "s": SER["sin_doy"], "c": SER["cos_doy"]})
    full = P.set_index("date")
    for i in range(lead):  # first rows: fill shifted values from the full panel (known history)
        d = SER["date"].iloc[i] - pd.Timedelta(days=lead)
        ex.loc[i, "tmax_L"] = full.loc[d, "cet_max"]; ex.loc[i, "hc7_L"] = full.loc[d, "heat_cum7"]
    return ex


def run_sarimax(lead):
    ex = sarimax_exog(lead); y = SER["ed_excess"].values
    Y, Pp, D = [], [], []
    for fi, (a, b, ya, yb, thr) in enumerate(folds_for(lead, TLAG)):
        origin = b["date"].min(); n_tr = SER_IDX[origin - pd.Timedelta(days=1)] + 1 - (DELAY - 1)
        mu_x, sd_x = ex.iloc[:n_tr].mean(), ex.iloc[:n_tr].std() + 1e-9
        exs = ((ex - mu_x) / sd_x).values
        # Every candidate is logged; only candidates that converged with a finite AIC enter the AIC comparison.
        cands = []
        for order in [(1, 0, 0), (1, 0, 1), (2, 0, 1)]:
            for so in [(0, 0, 0, 0), (1, 0, 0, 7)]:
                try:
                    r = SARIMAX(y[:n_tr], exog=exs[:n_tr], order=order, seasonal_order=so, trend="c").fit(disp=0, maxiter=200)
                    conv = bool(r.mle_retvals.get("converged", False)) if r.mle_retvals else False
                    cands.append(dict(order=order, so=so, res=r, aic=float(r.aic), converged=conv, error=""))
                except Exception as e:
                    cands.append(dict(order=order, so=so, res=None, aic=np.nan, converged=False, error=str(e)))
        valid = [c for c in cands if c["res"] is not None and c["converged"] and np.isfinite(c["aic"])]
        fallback = ""
        if valid:
            best = min(valid, key=lambda c: c["aic"])
        else:  # no converged candidate: take the lowest finite AIC and flag it (did not occur in the article)
            finite = [c for c in cands if c["res"] is not None and np.isfinite(c["aic"])]
            if not finite:
                raise RuntimeError(f"SARIMAX lead {lead} fold {fi}: no candidate fit")
            best = min(finite, key=lambda c: c["aic"]); fallback = "no converged candidate; lowest-AIC non-converged fit used"
        for c in cands:
            SARIMAX_CANDIDATES.append(dict(lead=lead, fold=fi, n_train=int(n_tr), order=str(c["order"]), seasonal=str(c["so"]),
                                           aic=round(c["aic"], 3) if np.isfinite(c["aic"]) else np.nan, converged=c["converged"],
                                           selected=c is best, error=c["error"]))
        order, so, r = best["order"], best["so"], best["res"]
        FIT_LOG.append(dict(model="SARIMAX", lead=lead, fold=fi, n_train=int(n_tr), order=str(order), seasonal=str(so),
                            converged=best["converged"], candidates_converged=len(valid), candidates=len(cands), fallback=fallback))
        last = SER_IDX[b["date"].max()] + lead
        rr = r.apply(y[:last+1], exog=exs[:last+1])
        for t in b["date"]:
            ti = SER_IDX[t]; s0 = ti - DELAY + 1; tgt = ti + lead  # last observed day = t - DELAY
            pr = rr.get_prediction(start=s0, end=tgt, dynamic=0)
            m_, s_ = pr.predicted_mean[-1], np.sqrt(pr.var_pred_mean[-1])
            Pp.append(1 - stats.norm.cdf((thr - m_) / max(s_, 1e-6)))
        Y += list(yb); D += list(b["date"])
    return np.array(Y), np.clip(np.array(Pp), 1e-6, 1-1e-6), np.array(D)


# ---------------------------------------------------------------- 3. LSTM (sklearn-compatible)
class LSTMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=8, epochs=150, lr=0.01, weight_decay=1e-3, seeds=5):
        self.hidden, self.epochs, self.lr, self.weight_decay, self.seeds = hidden, epochs, lr, weight_decay, seeds

    def _tensor(self, Xdf):
        Xv = np.asarray(Xdf, dtype=float)
        seq = Xv[:, :28].reshape(len(Xv), 14, 2)[:, ::-1, :]  # oldest -> newest
        seq = (seq - self.mu_) / self.sd_
        stat = (Xv[:, 28:] - self.smu_) / self.ssd_
        stat = np.repeat(stat[:, None, :], 14, axis=1)
        return torch.tensor(np.concatenate([seq, stat], axis=2), dtype=torch.float32)

    def fit(self, Xdf, y):
        Xv = np.asarray(Xdf, dtype=float); y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        seq = Xv[:, :28].reshape(len(Xv), 14, 2)
        self.mu_, self.sd_ = seq.mean((0, 1)), seq.std((0, 1)) + 1e-9
        self.smu_, self.ssd_ = Xv[:, 28:].mean(0), Xv[:, 28:].std(0) + 1e-9
        Xt = self._tensor(Xdf); yt = torch.tensor(y, dtype=torch.float32)
        self.models_ = []
        for s in range(self.seeds):
            torch.manual_seed(SEED + s)
            lstm = torch.nn.LSTM(Xt.shape[2], self.hidden, batch_first=True); head = torch.nn.Linear(self.hidden, 1)
            opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=self.lr, weight_decay=self.weight_decay)
            for _ in range(self.epochs):
                opt.zero_grad(); out, _h = lstm(Xt)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(head(out[:, -1]).squeeze(1), yt)
                loss.backward(); opt.step()
            self.models_.append((lstm, head))
        return self

    def predict_proba(self, Xdf):
        Xt = self._tensor(Xdf)
        with torch.no_grad():
            p = np.mean([torch.sigmoid(h(l(Xt)[0][:, -1])).squeeze(1).numpy() for l, h in self.models_], axis=0)
        return np.column_stack([1-p, p])

    def decision_function(self, Xdf):
        p = self.predict_proba(Xdf)[:, 1]; return np.log(p/(1-p+1e-12) + 1e-12)


def run_lstm(lead):
    y, p_, _, d = prospective_oof(MX, LSTM_FEATS, lead, make_est=lambda: LSTMClassifier(), hist=M)
    return y, p_, d


# ---------------------------------------------------------------- evaluation
rows, drows, oof = [], [], []
for L in LEADS:
    yP, pP, _, dP = prospective_oof(M, FEATS, L, hist=M)
    yT, pT, _, dT = prospective_oof(M, TMAX_LAGS, L, hist=M)
    for name, fn in [("Full DLNM (negative binomial)", run_dlnm),
                     ("Full DLNM, ORACLE target-day baseline", lambda L_: run_dlnm(L_, oracle_baseline=True)),
                     ("SARIMAX", run_sarimax), ("LSTM", run_lstm)]:
        y, p_, d = fn(L)
        oof.append(pd.DataFrame({"model": name, "lead": L, "date": d, "y": y, "p": p_}))
        s = summarise(y, p_, d); s.update(lead=L, model=name); rows.append(s)
        r = paired_dnb(yP, pP, dP, y, p_, d); r.update(lead=L, comparator=name, contrast="proposed minus model"); drows.append(r)
        r2 = paired_dnb(y, p_, d, yT, pT, dT); r2.update(lead=L, comparator=name, contrast="model minus lagged Tmax"); drows.append(r2)
        print(L, name, s["AUPRC"], s["NB"], "dNB(prop-model)", r["dNB"], r["lo"], r["hi"], flush=True)
perf = pd.DataFrame(rows)[["lead", "model"] + [c for c in rows[0] if c not in ("lead", "model")]]
save(perf, "R9_classical_benchmarks_performance.csv")
save(pd.DataFrame(drows), "R9_classical_benchmarks_netbenefit.csv")
save(pd.concat(oof), "R9_oof_predictions.csv"); save(pd.DataFrame(FIT_LOG), "R9_fit_log.csv")
save(pd.DataFrame(SARIMAX_CANDIDATES), "R9_sarimax_candidates.csv")
print(perf.to_string(index=False))
