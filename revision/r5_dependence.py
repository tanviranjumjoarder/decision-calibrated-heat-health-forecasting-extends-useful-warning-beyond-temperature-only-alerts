"""Revision analysis 5: uncertainty of the health-grid dependence findings and of the
joint-alert construction.

  * Kendall tau and Spearman rho with iid and 14-day moving-block bootstrap CIs
  * upper-tail dependence chi(q), q = 0.80..0.95, with block-bootstrap CIs
  * joint exceedance counts vs. the count expected under independence (exact binomial),
    and the Clopper-Pearson upper bound on the joint-exceedance probability
  * joint-alert sensitivity: P(health red AND grid red) under a Gaussian copula with tau at
    its CI bounds, against the independence product used in the submission
  * the grid marginal: prospective bottom-decile-surplus alert (features + day-ahead
    surplus) vs persistence and climatology; peak-demand regression skill with CIs
  * Spain weekly tau with block-bootstrap CI

Run: python revision/r5_dependence.py
"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr, binomtest, beta, norm, multivariate_normal
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from common import *

d0 = M.dropna(subset=["ed_excess", "grid_surplus"]).reset_index(drop=True)
x, y = d0["ed_excess"].values, d0["grid_sev"].values; n = len(x)
rows = []
tau = kendalltau(x, y)[0]; rho = spearmanr(x, y)[0]
for nm, fn in (("Kendall tau", lambda i: kendalltau(x[i], y[i])[0]), ("Spearman rho", lambda i: spearmanr(x[i], y[i])[0])):
    lo, hi = boot_stat(fn, n, B=2000); blo, bhi = boot_stat(fn, n, B=2000, block=14)
    rows.append(dict(country="GB", stat=nm, value=round(fn(np.arange(n)), 3), lo=round(lo, 3), hi=round(hi, 3),
                     blk_lo=round(blo, 3), blk_hi=round(bhi, 3), n=n))


def chi_u(a, b, q):
    fa = pd.Series(a).rank(pct=True).values; fb = pd.Series(b).rank(pct=True).values
    pb = np.mean(fb > q); return float(np.mean((fa > q) & (fb > q))/pb) if pb > 0 else np.nan


for q in (0.80, 0.85, 0.90, 0.95):
    fn = lambda i: chi_u(x[i], y[i], q)
    lo, hi = boot_stat(fn, n, B=2000, block=14)
    k = int(np.sum((pd.Series(x).rank(pct=True) > q) & (pd.Series(y).rank(pct=True) > q)))
    m1 = int(np.sum(pd.Series(x).rank(pct=True) > q)); m2 = int(np.sum(pd.Series(y).rank(pct=True) > q))
    exp_ind = m1*m2/n
    p_bin = binomtest(k, n, (m1/n)*(m2/n), alternative="greater").pvalue
    cp_hi = beta.ppf(0.975, k+1, n-k) if k < n else 1.0
    rows.append(dict(country="GB", stat=f"chi upper (q={q:.2f})", value=round(chi_u(x, y, q), 3), blk_lo=round(lo, 3),
                     blk_hi=round(hi, 3), joint_obs=k, joint_expected_indep=round(exp_ind, 2),
                     p_excess_joint=round(p_bin, 3), joint_prob_CP_upper=round(cp_hi, 4),
                     chi_upper_bound=round(cp_hi/(m2/n), 3), n=n))

# Spain weekly (summer weeks): tau with 4-week block bootstrap
sp = pd.read_csv(os.path.join(RES, "phase10_spain_weekly.csv"), parse_dates=["monday"])
su = sp[sp["monday"].dt.month.isin(WARM)].dropna(subset=["excess", "demand_peak"]).reset_index(drop=True)
a, b = su["excess"].values, su["demand_peak"].values
lo, hi = boot_stat(lambda i: kendalltau(a[i], b[i])[0], len(a), B=2000)
blo, bhi = boot_stat(lambda i: kendalltau(a[i], b[i])[0], len(a), B=2000, block=4)
rows.append(dict(country="ES", stat="Kendall tau (weekly, summer)", value=round(kendalltau(a, b)[0], 3), lo=round(lo, 3),
                 hi=round(hi, 3), blk_lo=round(blo, 3), blk_hi=round(bhi, 3), n=len(a)))
for q in (0.80, 0.90):
    lo, hi = boot_stat(lambda i: chi_u(a[i], b[i], q), len(a), B=2000, block=4)
    rows.append(dict(country="ES", stat=f"chi upper (q={q:.2f})", value=round(chi_u(a, b, q), 3), blk_lo=round(lo, 3),
                     blk_hi=round(hi, 3), n=len(a)))
dep = pd.DataFrame(rows); save(dep, "R5_dependence_uncertainty.csv"); print(dep.to_string())

# joint-alert sensitivity to the dependence assumption (Gaussian copula)
tau_rows = dep[(dep.country == "GB") & (dep.stat == "Kendall tau")].iloc[0]
cop = []
for ph, pg in ((0.10, 0.10), (0.30, 0.10), (0.50, 0.10), (0.30, 0.30), (0.50, 0.50)):
    for lab, t in (("independence (tau = 0)", 0.0), ("tau = block-CI lower", tau_rows.blk_lo), ("tau = block-CI upper", tau_rows.blk_hi)):
        r_ = np.sin(np.pi*t/2)
        pj = multivariate_normal(mean=[0, 0], cov=[[1, r_], [r_, 1]]).cdf([norm.ppf(ph), norm.ppf(pg)])
        cop.append(dict(p_health=ph, p_grid=pg, assumption=lab, tau=round(t, 3), p_joint=round(float(pj), 4),
                        ratio_to_product=round(float(pj)/(ph*pg), 2)))
save(pd.DataFrame(cop), "R5_joint_alert_copula_sensitivity.csv")

# grid marginal: prospective bottom-decile surplus alert
gm = []
G = M.copy(); G["grid_surplus_t"] = G["grid_surplus"]
for L in LEADS:
    for nm, feats in (("climate features + day-ahead surplus", FEATS + ["grid_surplus_t", "surplus_lag1"]),
                      ("persistence (day-ahead surplus only)", ["grid_surplus_t", "surplus_lag1"]),
                      ("climate features only", FEATS)):
        yy, pp, _, dd = prospective_oof(G, feats, L, target="grid_sev", hist=G)
        s = summarise(yy, pp, B=1000)
        clim = np.full_like(pp, yy.mean())
        s["BSS_vs_climatology"] = round(1 - s["brier"]/np.mean((clim-yy)**2), 3)
        s.update(model=nm, lead=L); gm.append(s)
gm = pd.DataFrame(gm); save(gm, "R5_grid_marginal.csv")
print(gm[["lead", "model", "events", "AUPRC", "AUPRC_lo", "AUPRC_hi", "base", "BSS_vs_climatology"]].to_string())

# peak-demand regression skill vs persistence with block-bootstrap CI
sk = []
for L in LEADS:
    dd = M.dropna(subset=["nd_peak"]).copy(); dd["fut"] = dd["nd_peak"].shift(-L)
    keep = (dd["date"].shift(-L) - dd["date"]).dt.days == L
    dd = dd[keep].dropna(subset=["fut"]).reset_index(drop=True)
    Yt, Pm, Pp_ = [], [], []
    for a_i, b_i in folds_rolling(dd):
        A, B = dd.iloc[a_i], dd.iloc[b_i]
        est = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("m", LinearRegression())]).fit(A[FEATS], A["fut"])
        Pm += list(est.predict(B[FEATS])); Yt += list(B["fut"]); Pp_ += list(B["nd_peak"])
    Yt, Pm, Pp_ = map(np.array, (Yt, Pm, Pp_))
    f = lambda i: 1 - np.sqrt(np.mean((Yt[i]-Pm[i])**2))/np.sqrt(np.mean((Yt[i]-Pp_[i])**2))
    lo, hi = boot_stat(f, len(Yt), B=2000, block=14)
    sk.append(dict(lead=L, skill_vs_persistence=round(f(np.arange(len(Yt))), 3), blk_lo=round(lo, 3), blk_hi=round(hi, 3), n=len(Yt)))
save(pd.DataFrame(sk), "R5_grid_demand_skill.csv"); print(pd.DataFrame(sk))
