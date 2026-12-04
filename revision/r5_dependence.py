"""Revision analysis 5: uncertainty of the health-grid dependence findings and of the
joint-alert construction.

  * Kendall tau and Spearman rho with iid and calendar-aware 14-day block-bootstrap CIs
  * finite-threshold co-exceedance chi(q) = P(health > q | grid > q), q = 0.80..0.95, compared
    with its value under independence, which is the marginal exceedance fraction (about 1 - q),
    NOT zero. Excess co-exceedance chi(q) - chi_indep with block-bootstrap CIs, and a surrogate
    test that preserves each series' serial dependence and seasonal margins: the health series is
    circularly shifted by a random offset of at least 14 days inside each season (GB) or whole
    summers are re-paired across years (Spain; keeps the shared seasonal shape), 2,000 surrogates
  * joint-alert scenarios under a Gaussian copula with tau at its interval limits (an
    illustrative assumption, not an estimate of conditional joint-alert probability)
  * the grid marginal: origin-fixed bottom-decile-surplus alert vs persistence; Brier skill
    against the climatology forecast that was available at each origin (the training-period
    event rate of the fold), with a paired block-bootstrap CI; the test-set prevalence is kept
    only as a retrospective (oracle) reference
  * peak-demand regression skill vs persistence; Spain weekly tau and chi(q) with 4-week blocks

Run: python revision/r5_dependence.py
"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr, norm, multivariate_normal
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from common import *

rng = np.random.default_rng(SEED)


def chi_u(a, b, q):
    fa = pd.Series(a).rank(pct=True).values; fb = pd.Series(b).rank(pct=True).values
    pb = np.mean(fb > q); return float(np.mean((fa > q) & (fb > q))/pb) if pb > 0 else np.nan


def chi_ref(a, q):
    return float(np.mean(pd.Series(a).rank(pct=True).values > q))


def shift_surrogate_p(a, b, dates, q, step_days, min_shift, B=2000):
    """P(joint exceedances >= observed) when `a` is circularly shifted within each season."""
    segs = segments(dates, step_days)
    fa = pd.Series(a).rank(pct=True).values > q; fb = pd.Series(b).rank(pct=True).values > q
    obs = int(np.sum(fa & fb)); ge = 0
    for _ in range(B):
        sa = fa.copy()
        for s in segs:
            m = len(s)
            if m > 2*min_shift: sa[s] = np.roll(fa[s], rng.integers(min_shift, m-min_shift+1))
        ge += int(np.sum(sa & fb) >= obs)
    return obs, (ge+1)/(B+1)


def year_swap_p(a, b, dates, q, B=2000):
    """Spain: pair health weeks of year i with grid weeks of another year j (aligned by week of
    the summer), which keeps each series' seasonal shape and serial structure but breaks the
    same-year co-occurrence. Returns observed joint count and P(surrogate >= observed)."""
    d = pd.DatetimeIndex(dates); yrs = d.year.values
    fa = pd.Series(a).rank(pct=True).values > q; fb = pd.Series(b).rank(pct=True).values > q
    obs = int(np.sum(fa & fb)); Y = sorted(set(yrs)); ge = 0
    A = {y: fa[yrs == y] for y in Y}; Bv = {y: fb[yrs == y] for y in Y}
    for _ in range(B):
        perm = rng.permutation(Y)
        while np.any(perm == np.array(Y)): perm = rng.permutation(Y)
        k = sum(int(np.sum(A[y][:min(len(A[y]), len(Bv[z]))] & Bv[z][:min(len(A[y]), len(Bv[z]))])) for y, z in zip(Y, perm))
        ge += int(k >= obs)
    return obs, (ge+1)/(B+1)


def dependence_rows(country, a, b, dates, step_days, block, qs):
    rows = []
    for nm, fn in (("Kendall tau", lambda i: kendalltau(a[i], b[i])[0]), ("Spearman rho", lambda i: spearmanr(a[i], b[i])[0])):
        lo, hi = boot_stat(fn, len(a)); blo, bhi = boot_stat(fn, len(a), block=block, dates=dates, step_days=step_days)
        rows.append(dict(country=country, stat=nm, value=round(fn(np.arange(len(a))), 3), lo=round(lo, 3), hi=round(hi, 3),
                         blk_lo=round(blo, 3), blk_hi=round(bhi, 3), n=len(a)))
    for q in qs:
        ref = chi_ref(a, q)
        fn = lambda i: chi_u(a[i], b[i], q)
        blo, bhi = boot_stat(fn, len(a), block=block, dates=dates, step_days=step_days)
        elo, ehi = boot_stat(lambda i: chi_u(a[i], b[i], q) - chi_ref(a[i], q), len(a), block=block, dates=dates, step_days=step_days)
        if country == "ES":
            k, p = year_swap_p(a, b, dates, q); test = "year-swap surrogate"
        else:
            k, p = shift_surrogate_p(a, b, dates, q, step_days, min_shift=block); test = "within-season circular shift"
        m1 = int(np.sum(pd.Series(a).rank(pct=True) > q)); m2 = int(np.sum(pd.Series(b).rank(pct=True) > q))
        rows.append(dict(country=country, stat=f"chi (q={q:.2f})", value=round(chi_u(a, b, q), 3), chi_independence=round(ref, 3),
                         blk_lo=round(blo, 3), blk_hi=round(bhi, 3), excess=round(chi_u(a, b, q)-ref, 3),
                         excess_blk_lo=round(elo, 3), excess_blk_hi=round(ehi, 3), joint_obs=k,
                         joint_expected_indep=round(m1*m2/len(a), 2), p_surrogate=round(p, 4), surrogate=test, n=len(a)))
    return rows


d0 = M.dropna(subset=["ed_excess", "grid_surplus"]).sort_values("date").reset_index(drop=True)
rows = dependence_rows("GB", d0["ed_excess"].values, d0["grid_sev"].values, d0["date"].values, 1, BLOCK_GB, (0.80, 0.85, 0.90, 0.95))
sp = pd.read_csv(os.path.join(RES, "phase10_spain_weekly.csv"), parse_dates=["monday"])
su = sp[sp["monday"].dt.month.isin(WARM)].dropna(subset=["excess", "demand_peak"]).sort_values("monday").reset_index(drop=True)
rows += dependence_rows("ES", su["excess"].values, su["demand_peak"].values, su["monday"].values, 7, BLOCK_ES, (0.80, 0.90))
dep = pd.DataFrame(rows); save(dep, "R5_dependence_uncertainty.csv"); print(dep.to_string())

# joint-alert scenarios (Gaussian copula; illustrative)
tau_r = dep[(dep.country == "GB") & (dep.stat == "Kendall tau")].iloc[0]
cop = []
for ph, pg in ((0.10, 0.10), (0.30, 0.10), (0.50, 0.10), (0.30, 0.30), (0.50, 0.50)):
    for lab, t in (("independence (tau = 0)", 0.0), ("tau = block-CI lower", tau_r.blk_lo), ("tau = block-CI upper", tau_r.blk_hi)):
        r_ = np.sin(np.pi*t/2)
        pj = multivariate_normal(mean=[0, 0], cov=[[1, r_], [r_, 1]]).cdf([norm.ppf(ph), norm.ppf(pg)])
        cop.append(dict(p_health=ph, p_grid=pg, assumption=lab, tau=round(t, 3), p_joint=round(float(pj), 4),
                        ratio_to_product=round(float(pj)/(ph*pg), 2)))
save(pd.DataFrame(cop), "R5_joint_alert_copula_sensitivity.csv")

# grid marginal: origin-fixed bottom-decile surplus alert, skill vs available climatology
gm = []
G = M.copy(); G["grid_surplus_t"] = G["grid_surplus"]
for L in LEADS:
    for nm, feats in (("climate features + day-ahead surplus", FEATS + ["grid_surplus_t", "surplus_lag1"]),
                      ("persistence (day-ahead surplus only)", ["grid_surplus_t", "surplus_lag1"]),
                      ("climate features only", FEATS)):
        yy, pp, ff, dd, meta = prospective_oof(G, feats, L, target="grid_sev", hist=G, delay=1, return_meta=True)
        rate = meta.dropna(subset=["train_base_rate"]).set_index("fold")["train_base_rate"]
        clim = rate.reindex(ff.astype(int)).values
        s = summarise(yy, pp, dd)
        dd_s, yy_s, pp_s, cl_s = sort_by_date(dd, yy, pp, clim)
        bs_cl = brier_score_loss(yy_s, cl_s)
        f = lambda i: 1 - brier_score_loss(yy_s[i], pp_s[i])/max(brier_score_loss(yy_s[i], cl_s[i]), 1e-9)
        lo, hi = boot_stat(f, len(yy_s), block=BLOCK_GB, dates=dd_s)
        s.update(model=nm, lead=L, BSS_vs_available_climatology=round(f(np.arange(len(yy_s))), 3), BSS_blk_lo=round(lo, 3),
                 BSS_blk_hi=round(hi, 3), brier_climatology=round(bs_cl, 4),
                 BSS_vs_test_prevalence_oracle=round(1 - s["brier"]/np.mean((yy.mean()-yy)**2), 3))
        gm.append(s)
gm = pd.DataFrame(gm); save(gm, "R5_grid_marginal.csv")
print(gm[["lead", "model", "events", "AUPRC", "BSS_vs_available_climatology", "BSS_blk_lo", "BSS_blk_hi", "BSS_vs_test_prevalence_oracle"]].to_string())

# peak-demand regression skill vs persistence with calendar block CI
sk = []
for L in LEADS:
    dd = M.dropna(subset=["nd_peak"]).copy(); dd["fut"] = dd["nd_peak"].shift(-L)
    keep = (dd["date"].shift(-L) - dd["date"]).dt.days == L
    dd = dd[keep].dropna(subset=["fut"]).reset_index(drop=True)
    Yt, Pm, Pp_, Dt = [], [], [], []
    for a_i, b_i in folds_rolling(dd):
        A, B_ = dd.iloc[a_i], dd.iloc[b_i]
        A = A[A["date"] + pd.Timedelta(days=L) < B_["date"].min()]
        est = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("m", LinearRegression())]).fit(A[FEATS], A["fut"])
        Pm += list(est.predict(B_[FEATS])); Yt += list(B_["fut"]); Pp_ += list(B_["nd_peak"]); Dt += list(B_["date"])
    Dt, Yt, Pm, Pp_ = sort_by_date(np.array(Dt), np.array(Yt), np.array(Pm), np.array(Pp_))
    f = lambda i: 1 - np.sqrt(np.mean((Yt[i]-Pm[i])**2))/np.sqrt(np.mean((Yt[i]-Pp_[i])**2))
    lo, hi = boot_stat(f, len(Yt), block=BLOCK_GB, dates=Dt)
    sk.append(dict(lead=L, skill_vs_persistence=round(f(np.arange(len(Yt))), 3), blk_lo=round(lo, 3), blk_hi=round(hi, 3), n=len(Yt)))
save(pd.DataFrame(sk), "R5_grid_demand_skill.csv"); print(pd.DataFrame(sk))
