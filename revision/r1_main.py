"""Revision analysis 1: retrospective temporal re-evaluation of the GB health alert under the
protocol of common.py (outcome-publication delay, origin-specific thresholds, training-only
fitting), stronger temperature-based benchmarks, epidemiological/ML comparators with purged
training-only tuning, simple alert rules (including alert-every-day), the effect of calibration,
and decision curves with calendar-aware block-bootstrap uncertainty.

Run: python revision/r1_main.py   (CPU, about 15 minutes)
"""
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss
from common import *

np.random.seed(SEED)
from models import Tuned, TUNE_LOG, INNER_LOG, C_GRID, GBM_GRID, GAM_COLS, add_crossbasis, gam_est, gbm_est

P2, CB = add_crossbasis(P)
MM = M.merge(P2[["date"] + CB], on="date", how="left")


MODELS = {
    # name: (data, features, estimator factory)
    "Proposed (full, C=0.5)": (M, FEATS, lambda: base_logistic(0.5)),
    "Temp-only: lagged Tmax": (M, TMAX_LAGS, lambda: base_logistic(0.5)),
    "Temp-only: Tmax + cumulative heat": (M, CUMHEAT, lambda: base_logistic(0.5)),
    "Temp-only: all temperature features": (M, TEMP_STRONG, lambda: base_logistic(0.5)),
    "Seasonality only (sin/cos day-of-year)": (M, SEASON, lambda: base_logistic(0.5)),
    "Proposed, C tuned": (M, FEATS, lambda: Tuned(base_logistic(), C_GRID, "logistic_C")),
    "GAM-style spline logistic": (M, GAM_COLS + SEASON, lambda: Tuned(gam_est(), C_GRID, "gam_C")),
    "DLNM-style lagged-temperature logistic": (MM, CB, lambda: Tuned(base_logistic(), C_GRID, "dlnm_C")),
    "Gradient boosting, tuned": (M, FEATS, lambda: Tuned(gbm_est(), GBM_GRID, "gbm")),
    "Autoregressive (published ED excess)": (M, SETS["ar_only"], lambda: base_logistic(0.5)),
    "Proposed + autoregressive": (M, SETS["full_ar"], lambda: base_logistic(0.5)),
}
PRIMARY = "Proposed (full, C=0.5)"
SEAS = "Seasonality only (sin/cos day-of-year)"

perf, dnb_rows, metas, preds = [], [], [], {}
for L in LEADS:
    for name, (df, feats, fac) in MODELS.items():
        y, p_, f_, d_, meta = prospective_oof(df, feats, L, make_est=fac, hist=M, return_meta=True, tag=name)
        preds[(name, L)] = (y, p_, d_)
        s = summarise(y, p_, d_); s.update(model=name, lead=L); perf.append(s)
        if name == PRIMARY:
            meta["lead"] = L; metas.append(meta)
        print(f"L={L} {name:40s} AUPRC={s['AUPRC']:.3f} NB={s['NB']:+.4f} TP={s['TP']} FP={s['FP']} slope={s['cal_slope']}", flush=True)
    yA, pA, dA = preds[(PRIMARY, L)]
    for name in MODELS:
        if name == PRIMARY: continue
        yB, pB, dB = preds[(name, L)]
        r = paired_dnb(yA, pA, dA, yB, pB, dB); r.update(lead=L, comparator=name); dnb_rows.append(r)
    # seasonality-only versus the temperature-only alerts (is the season alone better?)
    yS, pS, dS = preds[(SEAS, L)]
    for name in ("Temp-only: lagged Tmax", "Temp-only: all temperature features"):
        yB, pB, dB = preds[(name, L)]
        r = paired_dnb(yS, pS, dS, yB, pB, dB); r.update(lead=L, comparator=f"[Seasonality only] minus [{name}]"); dnb_rows.append(r)
    # deterministic rules (no model, no calibration), alert-all and never-alert
    tA = pd.DataFrame({"date": dA}).merge(M[["date", "cet_max", "heatwave_flag"]], on="date", how="left")
    rules = {"Rule: Tmax(t) >= 25 C": tA["cet_max"].values >= 25, "Rule: Tmax(t) >= 27 C": tA["cet_max"].values >= 27,
             "Rule: heatwave flag (3 d >= 25 C)": tA["heatwave_flag"].values == 1,
             "Alert every day": np.ones(len(dA), bool), "Never alert": np.zeros(len(dA), bool)}
    for rname, al in rules.items():
        r = paired_rule(yA, pA, dA, al); r.update(lead=L, comparator=rname); dnb_rows.append(r)
        perf.append(dict(model=rname, lead=L, n=len(yA), events=int(yA.sum()), base=round(yA.mean(), 3),
                         NB=round(nb_rule(yA, al), 4), alerts=int(al.sum()), TP=int((al & (yA == 1)).sum()),
                         FP=int((al & (yA == 0)).sum()), FN=int((~al & (yA == 1)).sum())))

perf = pd.DataFrame(perf); dnb = pd.DataFrame(dnb_rows); metas = pd.concat(metas)
save(perf, "R1_model_performance.csv"); save(dnb, "R1_netbenefit_differences.csv")
save(metas, "R1_fold_origins_thresholds.csv"); save(pd.DataFrame(TUNE_LOG), "R1_tuning_log.csv")
save(pd.DataFrame(INNER_LOG), "R1_inner_split_log.csv")

# --- does calibration help? calibrated versus uncalibrated fits on identical test rows
cal = []
for L in LEADS:
    for name in (PRIMARY, "Temp-only: lagged Tmax", SEAS):
        df, feats, fac = MODELS[name]
        yC, pC, dC = preds[(name, L)]
        yU, pU, _, dU = prospective_oof(df, feats, L, make_est=fac, hist=M, calib="none")
        row = dict(lead=L, model=name)
        for k_, fn in (("NB", lambda y, p: nb(y, p)), ("brier", brier_score_loss), ("logloss", ll)):
            r = paired_metric(yC, pC, dC, yU, pU, dU, fn)
            row.update({f"{k_}_cal": round(fn(yC, pC), 4), f"{k_}_uncal": round(fn(*sort_by_date(dU, yU, pU)[1:]), 4),
                        f"d{k_}": r["diff"], f"d{k_}_blk_lo": r["blk_lo"], f"d{k_}_blk_hi": r["blk_hi"]})
        sU = cal_slope_int(yU, pU); row.update(slope_cal=round(cal_slope_int(yC, pC)[0], 2), slope_uncal=round(sU[0], 2))
        cal.append(row)
save(pd.DataFrame(cal), "R1_calibration_effect.csv")

# --- decision curves with calendar-aware block-bootstrap bands (500 replicates), all leads
grid = np.round(np.arange(0.03, 0.41, 0.01), 2); dc = []
for L in LEADS:
    for name in [PRIMARY, "Temp-only: lagged Tmax", "Temp-only: all temperature features",
                 "Temp-only: Tmax + cumulative heat", "Gradient boosting, tuned", SEAS]:
        d_, y, p_ = sort_by_date(preds[(name, L)][2], *preds[(name, L)][:2])
        for t in grid:
            lo, hi = boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=500, block=BLOCK_GB, dates=d_)
            dc.append(dict(lead=L, model=name, pt=t, NB=nb(y, p_, t), lo=lo, hi=hi))
    y, _, _ = preds[(PRIMARY, L)]; b = y.mean()
    for t in grid: dc.append(dict(lead=L, model="Treat all", pt=t, NB=b-(1-b)*t/(1-t), lo=np.nan, hi=np.nan))
save(pd.DataFrame(dc), "R1_decision_curves.csv")

# --- pooled OOF predictions for figures / reproducibility
rows = []
for (name, L), (y, p_, d_) in preds.items():
    rows += [dict(model=name, lead=L, date=str(pd.Timestamp(x).date()), y=int(a), p=float(b)) for a, b, x in zip(y, p_, d_)]
save(pd.DataFrame(rows), "R1_oof_predictions.csv")
save(pd.DataFrame(CAL_LOG), "R1_calibration_log.csv")

# --- original (retrospective) protocol reproduced for transparency: full-sample threshold,
#     test-base-rate p_t, labels known the day after they occur (delay = 1) as submitted
orig = []
for L in LEADS:
    y1, p1, _, d1 = prospective_oof(M, FEATS, L, calib="platt_cv3", threshold_mode="full", delay=1)
    y2, p2, _, d2 = prospective_oof(M, TMAX_LAGS, L, calib="platt_cv3", threshold_mode="full", delay=1)
    pt = min(max(float(y1.mean()), 0.06), 0.35)
    orig.append(dict(lead=L, protocol="original (full-sample threshold, test base-rate p_t)", pt=round(pt, 3), events=int(y1.sum()),
                     **{k: v for k, v in paired_dnb(y1, p1, d1, y2, p2, d2, pt=pt).items() if k in ("dNB", "lo", "hi", "blk_lo", "blk_hi", "n")}))
save(pd.DataFrame(orig), "R1_original_protocol_check.csv")
print(pd.DataFrame(orig))
print(dnb[dnb.lead == 7][["comparator", "dNB", "lo", "hi", "blk_lo", "blk_hi", "TP_A", "FP_A", "TP_B", "FP_B"]].to_string())
