"""Revision analysis 6: Spain as a second case study (weekly all-cause mortality, 2015-2026)
evaluated with the same origin-fixed rules as Great Britain.

Timing. Rows are ISO weeks labelled by their Monday. A forecast with origin week t is issued at
the end of week t (Sunday) using temperature for weeks <= t; deaths are used only for weeks
<= t-1 (a one-week publication delay). Both the origin week and the target week t+L must start
in June-September, matching the GB warm-season construction.

For each test summer s (season-forward folds, s = 2017..2026):
  * Serfling baseline (trend + annual + semi-annual harmonics) fitted only on weeks before the
    first test origin, excluding the 2020-2022 pandemic weeks
  * excess for training AND test weeks computed from that origin-specific baseline
  * red week = excess >= 90th percentile of training-period summer excess (pandemic weeks excluded)
  * logistic head (C = 0.5), Platt calibration within training data, p_t = 0.10
Samples: (i) all test summers 2017-2025; (ii) excluding the 2020-22 test summers (primary);
(iii) additionally excluding pandemic-era target weeks from training and calibration.
Uncertainty: calendar-aware 4-week moving blocks within each summer, 2,000 replicates.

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
ES = dict(block=BLOCK_ES, step_days=7)

SETS_ES = {"Proposed (temperature + calendar)": ["tmax_w0", "tmax_lag1", "heat_cum2", "sin", "cos"],
           "Temp-only: weekly Tmax": ["tmax_w0", "tmax_lag1"],
           "Temp-only: Tmax + cumulative heat": ["tmax_w0", "tmax_lag1", "heat_cum2"],
           "Seasonality only": ["sin", "cos"],
           "Proposed + humidity": ["tmax_w0", "tmax_lag1", "heat_cum2", "sin", "cos", "app_w0", "rh_w0"]}
SAMPLES = {"all": "all test summers 2017-2025",
           "excl_test": "excluding 2020-22 test summers",
           "excl_test_train": "excluding 2020-22 test summers and pandemic-era training outcomes"}


def es_oof(feats, L, sample="excl_test", delay_wk=1):
    Y, Pp, D, meta = [], [], [], []
    d = sp.copy(); d["y_date"] = d["monday"].shift(-L)
    tgt_summer = pd.Series(summer).shift(-L, fill_value=False).values
    tgt_covid = pd.Series(covid).shift(-L, fill_value=False).values
    keep = ((d["y_date"]-d["monday"]).dt.days == 7*L).values & summer & tgt_summer
    for s in range(2017, 2027):
        if sample != "all" and s in (2020, 2021, 2022): continue
        test = keep & (d["monday"].dt.year == s).values
        if test.sum() == 0: continue
        origin = d.loc[test, "monday"].min()
        cut = origin - pd.Timedelta(weeks=delay_wk - 1)   # deaths published delay_wk weeks after the week ends
        fitm = (d["monday"] < cut).values & ~covid
        beta = np.linalg.lstsq(XB[fitm], sp["deaths"].values[fitm], rcond=None)[0]
        exc = sp["deaths"].values - XB @ beta
        d["y_val"] = pd.Series(exc).shift(-L).values
        thr = np.quantile(exc[(d["monday"] < cut).values & summer & ~covid], 0.90)
        tr = keep & (d["y_date"] < cut).values & ~np.isnan(d["y_val"].values)
        if sample == "excl_test_train": tr = tr & ~tgt_covid
        A, B = d[tr], d[test & ~np.isnan(d["y_val"].values)]
        ya = (A["y_val"] >= thr).astype(int).values; yb = (B["y_val"] >= thr).astype(int).values
        meta.append(dict(test_summer=s, origin_week_start=origin.date(), issue_date=(origin + pd.Timedelta(days=6)).date(),
                         first_target_week_start=B["y_date"].min().date(), last_target_week_end=(B["y_date"].max()+pd.Timedelta(days=6)).date(),
                         n_train=len(A), train_pos=int(ya.sum()), train_pandemic_targets=int(tgt_covid[tr].sum()),
                         n_test=len(B), test_pos=int(yb.sum()), thr=round(float(thr), 0), delay_wk=delay_wk))
        if ya.sum() < 2: continue
        Xa, Xb = A[feats].copy(), B[feats].copy()
        Xa.index = pd.DatetimeIndex(A["monday"].values); Xb.index = pd.DatetimeIndex(B["monday"].values)
        pb, _ = platt_cv3(lambda: base_logistic(0.5), Xa, ya, Xb)
        Y += list(yb); Pp += list(pb); D += list(B["monday"])
    return np.array(Y), np.array(Pp), np.array(D), pd.DataFrame(meta)


rows, dn, oof, metas = [], [], [], []
for sk, tag in SAMPLES.items():
    for L in (1, 2):
        res = {}
        sets = dict(SETS_ES); sets["ORACLE perfect prognosis (proposed + observed target-week Tmax)"] = SETS_ES["Proposed (temperature + calendar)"] + [f"fut{L}_tmax"]
        for nm, feats in sets.items():
            y, p_, d_, meta = es_oof(feats, L, sk); res[nm] = (y, p_, d_)
            s = summarise(y, p_, d_, **ES); s.update(model=nm, lead_weeks=L, sample=tag); rows.append(s)
            if nm.startswith("Proposed ("): metas.append(meta.assign(lead_weeks=L, sample=tag))
        yA, pA, dA = res["Proposed (temperature + calendar)"]
        for nm in sets:
            if nm.startswith("Proposed ("): continue
            if nm == "Proposed + humidity":
                r = paired_dnb(*res[nm], yA, pA, dA, **ES); r.update(comparator="humidity added: [Proposed + humidity] minus [Proposed]")
            else:
                r = paired_dnb(yA, pA, dA, *res[nm], **ES); r.update(comparator=f"[Proposed] minus [{nm}]")
            r.update(lead_weeks=L, sample=tag); dn.append(r)
        if sk == "excl_test":
            for nm, (y_, p__, d__) in res.items():
                oof.append(pd.DataFrame({"model": nm, "lead_weeks": L, "monday": d__, "y": y_, "p": p__}))
perf = pd.DataFrame(rows); dn = pd.DataFrame(dn)
save(perf, "R6_spain_performance.csv"); save(dn, "R6_spain_netbenefit_differences.csv")
save(pd.concat(metas), "R6_spain_fold_origins.csv"); save(pd.concat(oof), "R6_spain_oof_predictions.csv")
print(perf[["sample", "lead_weeks", "model", "n", "events", "AUPRC", "NB", "TP", "FP", "cal_slope"]].to_string())
print(dn[["sample", "lead_weeks", "comparator", "dNB", "blk_lo", "blk_hi"]].to_string())


# --- descriptive claims with uncertainty, both countries ---
def gpd_xi(v):
    v = v[np.isfinite(v)]; u = np.quantile(v, 0.9); e = v[v > u]-u
    return genpareto.fit(e, floc=0)[0] if len(e) >= 10 else np.nan


beta_all = np.linalg.lstsq(XB[~covid], sp["deaths"].values[~covid], rcond=None)[0]
sp["excess_full"] = sp["deaths"] - XB @ beta_all
gbv, gbd = M["ed_excess"].values, M["date"].values
esm = sp[summer & ~covid].dropna(subset=["excess_full"])
desc = []
for c, v, dts, blk, st in (("GB (daily ED excess, 233 d)", gbv, gbd, BLOCK_GB, 1),
                           ("ES (weekly mortality excess, summer, non-pandemic years)", esm["excess_full"].values, esm["monday"].values, BLOCK_ES, 7)):
    lo, hi = boot_stat(lambda i: gpd_xi(v[i]), len(v), block=blk, dates=dts, step_days=st)
    desc.append(dict(sample=c, stat="GPD shape xi (u = 90th pct)", value=round(gpd_xi(v), 2), blk_lo=round(lo, 2), blk_hi=round(hi, 2)))
su = esm.dropna(subset=["tmax"])
a, b = su["tmax"].values, su["excess_full"].values
lo, hi = boot_stat(lambda i: pearsonr(a[i], b[i])[0], len(a), block=BLOCK_ES, dates=su["monday"].values, step_days=7)
desc.append(dict(sample="ES (weekly, summer, non-pandemic years)", stat="heat-mortality Pearson r", value=round(pearsonr(a, b)[0], 2), blk_lo=round(lo, 2), blk_hi=round(hi, 2)))
save(pd.DataFrame(desc), "R6_descriptive_uncertainty.csv"); print(pd.DataFrame(desc))

# decision-threshold range for Spain (test-period event rates exceed the historical 10 %)
pr = []
for sk in ("all", "excl_test"):
    for L in (1, 2):
        yA, pA, dA, _ = es_oof(SETS_ES["Proposed (temperature + calendar)"], L, sk)
        for nm in ("Temp-only: weekly Tmax", "Seasonality only"):
            yB, pB, dB, _ = es_oof(SETS_ES[nm], L, sk)
            for pt in (0.10, 0.20, 0.30, 0.40):
                r = paired_dnb(yA, pA, dA, yB, pB, dB, pt=pt, **ES)
                pr.append(dict(sample=SAMPLES[sk], lead_weeks=L, comparator=nm, pt=pt, base=round(yA.mean(), 3),
                               **{k: r[k] for k in ("dNB", "lo", "hi", "blk_lo", "blk_hi")}))
save(pd.DataFrame(pr), "R6_spain_threshold_range.csv")

# publication-delay sensitivity: deaths treated as published 1-4 weeks after the week ends
dl = []
for dw in (1, 2, 3, 4):
    for L in (1, 2):
        yA, pA, dA, mA = es_oof(SETS_ES["Proposed (temperature + calendar)"], L, "excl_test", delay_wk=dw)
        for nm in ("Temp-only: weekly Tmax", "Seasonality only"):
            yB, pB, dB, _ = es_oof(SETS_ES[nm], L, "excl_test", delay_wk=dw)
            r = paired_dnb(yA, pA, dA, yB, pB, dB, **ES)
            dl.append(dict(delay_weeks=dw, lead_weeks=L, comparator=f"[Proposed] minus [{nm}]", n=r["n"], events=r["events"],
                           red_week_rate=round(float(yA.mean()), 3), mean_thr=round(float(mA.thr.mean()), 0),
                           **{k: r[k] for k in ("dNB", "blk_lo", "blk_hi")}))
save(pd.DataFrame(dl), "R6_spain_delay_sensitivity.csv"); print(pd.DataFrame(dl).to_string(index=False))
