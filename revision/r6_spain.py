"""Revision analysis 6: Spain as a second, fully specified case study (weekly all-cause
mortality, 2015-2026) evaluated with the same prospective rules as Great Britain.

Prospective construction for each test summer s (season-forward folds, s = 2017..2026):
  * Serfling baseline (trend + annual + semi-annual harmonics) fitted only on weeks before
    the first test week of summer s, excluding the 2020-2022 pandemic weeks
  * excess for training AND test weeks computed from that origin-specific baseline
  * red week = excess >= 90th percentile of training-period summer excess
  * logistic head (C = 0.5), pre-specified Platt calibration within training data
  * decision threshold p_t = 0.10

Leads: 1 and 2 weeks. Features known at the end of week t: weekly maximum of the
population-weighted daily maximum temperature (four cities, ERA5) for weeks t and t-1,
two-week cumulative heat above 25 degC, and week-of-year harmonics.

Also: GPD tail-shape bootstrap CIs for both countries and the heat-mortality association.
Run: python revision/r6_spain.py
"""
import numpy as np, pandas as pd
from scipy.stats import genpareto, pearsonr
from common import *

sp = pd.read_csv(os.path.join(RES, "phase10_spain_weekly.csv"), parse_dates=["monday"]).sort_values("monday").reset_index(drop=True)
sp = sp[sp["monday"] >= "2015-01-01"].reset_index(drop=True)
wo = sp["iso_wk"]
sp["sin"] = np.sin(2*np.pi*wo/52.18); sp["cos"] = np.cos(2*np.pi*wo/52.18)
sp["tmax_w0"] = sp["tmax"]; sp["tmax_lag1"] = sp["tmax"].shift(1)
sp["heat_cum2"] = (sp["tmax"].clip(lower=25)-25).rolling(2, min_periods=1).sum()
sp["app_w0"] = sp["app"]; sp["rh_w0"] = sp["rh"]
for L in (1, 2): sp[f"fut{L}_tmax"] = sp["tmax"].shift(-L)
tt = (sp["monday"]-sp["monday"].min()).dt.days/365.25
XB = np.column_stack([np.ones(len(sp)), tt, np.sin(2*np.pi*wo/52.18), np.cos(2*np.pi*wo/52.18),
                      np.sin(4*np.pi*wo/52.18), np.cos(4*np.pi*wo/52.18)])
covid = sp["iso_year"].isin([2020, 2021, 2022]).values
summer = sp["monday"].dt.month.isin(WARM).values

SETS_ES = {"Proposed (temperature + calendar)": ["tmax_w0", "tmax_lag1", "heat_cum2", "sin", "cos"],
           "Temp-only: weekly Tmax": ["tmax_w0", "tmax_lag1"],
           "Temp-only: Tmax + cumulative heat": ["tmax_w0", "tmax_lag1", "heat_cum2"],
           "Seasonality only": ["sin", "cos"],
           "Proposed + humidity": ["tmax_w0", "tmax_lag1", "heat_cum2", "sin", "cos", "app_w0", "rh_w0"]}


def es_oof(feats, L, exclude_covid_test=False):
    Y, Pp, D, meta = [], [], [], []
    d = sp.copy(); d["y_date"] = d["monday"].shift(-L)
    keep = ((d["y_date"]-d["monday"]).dt.days == 7*L) & summer
    for s in range(2017, 2027):
        if exclude_covid_test and s in (2020, 2021, 2022): continue
        test = keep & (d["monday"].dt.year == s).values
        if test.sum() == 0: continue
        origin = d.loc[test, "monday"].min()
        fitm = (d["monday"] < origin).values & ~covid
        beta = np.linalg.lstsq(XB[fitm], sp["deaths"].values[fitm], rcond=None)[0]
        exc = sp["deaths"].values - XB @ beta
        d["y_val"] = pd.Series(exc).shift(-L).values
        thr = np.quantile(exc[(d["monday"] < origin).values & summer & ~covid], 0.90)
        tr = keep & (d["y_date"] < origin).values & ~np.isnan(d["y_val"].values)
        A, B = d[tr], d[test & ~np.isnan(d["y_val"].values)]
        ya = (A["y_val"] >= thr).astype(int).values; yb = (B["y_val"] >= thr).astype(int).values
        meta.append(dict(test_summer=s, origin=origin.date(), n_train=len(A), train_pos=int(ya.sum()),
                         n_test=len(B), test_pos=int(yb.sum()), thr=round(float(thr), 0)))
        if ya.sum() < 2: continue
        pb, _ = platt_cv3(lambda: base_logistic(0.5), A[feats], ya, B[feats])
        Y += list(yb); Pp += list(pb); D += list(B["monday"])
    return np.array(Y), np.array(Pp), np.array(D), pd.DataFrame(meta)


rows, dn, oof = [], [], []
for excl in (False, True):
    tag = "excluding 2020-22 test summers" if excl else "all test summers 2017-2026"
    for L in (1, 2):
        res = {}
        sets = dict(SETS_ES); sets["Perfect-prognosis (proposed + target-week Tmax)"] = SETS_ES["Proposed (temperature + calendar)"] + [f"fut{L}_tmax"]
        for nm, feats in sets.items():
            y, p_, d_, meta = es_oof(feats, L, excl); res[nm] = (y, p_, d_)
            s = summarise(y, p_, B=1000); s.update(model=nm, lead_weeks=L, sample=tag); rows.append(s)
            if nm.startswith("Proposed (") and L == 1 and not excl: save(meta, "R6_spain_fold_origins.csv")
        yA, pA, dA = res["Proposed (temperature + calendar)"]
        for nm in sets:
            if nm.startswith("Proposed (") : continue
            r = paired_dnb(yA, pA, dA, *res[nm], B=1000); r.update(comparator=nm, lead_weeks=L, sample=tag); dn.append(r)
        if excl:  # out-of-fold predictions for the Spanish calibration and decision-curve panels (Fig. 7)
            for nm, (y_, p__, d__) in res.items():
                oof.append(pd.DataFrame({"model": nm, "lead_weeks": L, "monday": d__, "y": y_, "p": p__}))
perf = pd.DataFrame(rows); dn = pd.DataFrame(dn)
save(perf, "R6_spain_performance.csv"); save(dn, "R6_spain_netbenefit_differences.csv")
save(pd.concat(oof), "R6_spain_oof_predictions.csv")
print(perf[["sample", "lead_weeks", "model", "events", "AUPRC", "AUPRC_lo", "AUPRC_hi", "NB", "cal_slope"]].to_string())
print(dn[["sample", "lead_weeks", "comparator", "dNB", "lo", "hi", "blk_lo", "blk_hi"]].to_string())

# --- descriptive claims with uncertainty, both countries ---
def gpd_xi(v):
    v = v[np.isfinite(v)]; u = np.quantile(v, 0.9); e = v[v > u]-u
    return genpareto.fit(e, floc=0)[0] if len(e) >= 10 else np.nan
gb = M["ed_excess"].values
beta_all = np.linalg.lstsq(XB[~covid], sp["deaths"].values[~covid], rcond=None)[0]
sp["excess_full"] = sp["deaths"] - XB @ beta_all
es = sp.loc[summer, "excess_full"].values
desc = []
for c, v, blk in (("GB (daily ED excess, 233 d)", gb, 14), ("ES (weekly mortality excess, summer)", es, 4)):
    lo, hi = boot_stat(lambda i: gpd_xi(v[i]), len(v), B=1000, block=blk)
    desc.append(dict(sample=c, stat="GPD shape xi (u = 90th pct)", value=round(gpd_xi(v), 2), blk_lo=round(lo, 2), blk_hi=round(hi, 2)))
su = sp[summer].dropna(subset=["tmax", "excess_full"])
a, b = su["tmax"].values, su["excess_full"].values
lo, hi = boot_stat(lambda i: pearsonr(a[i], b[i])[0], len(a), B=2000, block=4)
desc.append(dict(sample="ES (weekly, summer)", stat="heat-mortality Pearson r", value=round(pearsonr(a, b)[0], 2), blk_lo=round(lo, 2), blk_hi=round(hi, 2)))
save(pd.DataFrame(desc), "R6_descriptive_uncertainty.csv"); print(pd.DataFrame(desc))

# decision-threshold range for Spain (test-period event rates exceed the historical 10 %)
pr = []
for excl in (False, True):
    tag = "excluding 2020-22 test summers" if excl else "all test summers 2017-2026"
    for L in (1, 2):
        yA, pA, dA, _ = es_oof(SETS_ES["Proposed (temperature + calendar)"], L, excl)
        for nm in ("Temp-only: weekly Tmax", "Seasonality only"):
            yB, pB, dB, _ = es_oof(SETS_ES[nm], L, excl)
            for pt in (0.10, 0.20, 0.30, 0.40):
                r = paired_dnb(yA, pA, dA, yB, pB, dB, pt=pt, B=1000)
                pr.append(dict(sample=tag, lead_weeks=L, comparator=nm, pt=pt, base=round(yA.mean(), 3),
                               **{k: r[k] for k in ("dNB", "lo", "hi", "blk_lo", "blk_hi")}))
save(pd.DataFrame(pr), "R6_spain_threshold_range.csv"); print(pd.DataFrame(pr).to_string())
