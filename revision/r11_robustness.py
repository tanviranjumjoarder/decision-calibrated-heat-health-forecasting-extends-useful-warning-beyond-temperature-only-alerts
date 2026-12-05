"""R11 - robustness and transparency analyses requested in the second internal review (exploratory).

  1. Block-length sensitivity of the main 7-day net-benefit contrasts (iid; 3-28-day calendar blocks;
     7-day circular blocks within each run of contiguous dates).
  2. Season-specific results and leave-one-season-out influence (evaluation sets, models not refitted).
  3. Episode-level evaluation: runs of consecutive red target days; onset and any-day detection,
     false-alert episodes and alert days.
  4. Brier skill of the health alerts against each fold's training climatology.
  5. Inner-threshold sensitivity for the tuned benchmarks (inner splits relabelled with the threshold
     published by each inner validation origin).
  6. Calibration method comparison with fallback frequencies, and tuning fallback frequencies.
Outputs: results_revision/R11_*.csv
"""
import numpy as np, pandas as pd
from common import *
from forecasts import forecast_features
from models import Tuned, TUNE_LOG, C_GRID, GBM_GRID, GAM_COLS, add_crossbasis, gam_est, gbm_est

L7 = 7
oof = pd.read_csv(os.path.join(OUT, "R1_oof_predictions.csv"), parse_dates=["date"])
FC = forecast_features(P)
MX = M.merge(FC, on="date", how="left")
fcf = [f"fc_tmax_{L7}", f"fc_cum3_{L7}"]


def get(name, L=L7):
    d = oof[(oof.model == name) & (oof.lead == L)].sort_values("date")
    return d.y.values, d.p.values, d.date.values


MODELS = {"proposed": "Proposed (full, C=0.5)", "lagged": "Temp-only: lagged Tmax",
          "cumheat": "Temp-only: Tmax + cumulative heat", "season": "Seasonality only (sin/cos day-of-year)",
          "gam": "GAM-style spline logistic"}
R = {k: get(v) for k, v in MODELS.items()}
yF, pF, _, dF = prospective_oof(MX, FEATS + fcf, L7, hist=M)
yT, pT, _, dT = prospective_oof(MX, TMAX_LAGS + fcf, L7, hist=M)
R["proposed_fc"] = tuple(sort_by_date(dF, yF, pF)[i] for i in (1, 2, 0))
R["lagged_fc"] = tuple(sort_by_date(dT, yT, pT)[i] for i in (1, 2, 0))
CONTRASTS = [("proposed", "lagged", "Proposed minus lagged Tmax (designated primary)"),
             ("proposed", "cumheat", "Proposed minus Tmax + cumulative heat"),
             ("proposed", "season", "Proposed minus seasonality only"),
             ("proposed", "gam", "Proposed minus GAM-style"),
             ("proposed_fc", "lagged_fc", "[Proposed + forecast] minus [lagged Tmax + forecast]")]


def aligned(a, b):
    A = pd.DataFrame({"d": R[a][2], "y": R[a][0], "p": R[a][1]})
    Bf = pd.DataFrame({"d": R[b][2], "q": R[b][1]})
    m = A.merge(Bf, on="d").sort_values("d")
    return m.y.values, m.p.values, m.q.values, pd.DatetimeIndex(m.d.values)


def circular_idx(dates, block, B, seed=SEED):
    rng = np.random.default_rng(seed); segs = segments(dates.values, 1)
    for _ in range(B):
        parts = []
        for s in segs:
            m = len(s); st = rng.integers(0, m, int(np.ceil(m / block)))
            parts.append(np.concatenate([s[(a + np.arange(block)) % m] for a in st])[:m])
        yield np.concatenate(parts)


# 1. block length ----------------------------------------------------------------------------------
rows = []
for a, b, lab in CONTRASTS:
    y, p1, p2, dd = aligned(a, b)
    f = lambda i: nb(y[i], p1[i]) - nb(y[i], p2[i])
    obs = f(np.arange(len(y)))
    specs = [("iid", None)] + [(f"{k}-day blocks", k) for k in (3, 7, 14, 21, 28)]
    for nm, bl in specs:
        lo, hi = boot_stat(f, len(y), 2000, bl, dd.values if bl else None)
        rows.append(dict(contrast=lab, bootstrap=nm, dNB=round(obs, 4), lo=round(lo, 4), hi=round(hi, 4), includes_zero=lo <= 0 <= hi))
    lo, hi = ci([f(i) for i in circular_idx(dd, 7, 2000)])
    rows.append(dict(contrast=lab, bootstrap="7-day circular blocks", dNB=round(obs, 4), lo=round(lo, 4), hi=round(hi, 4), includes_zero=lo <= 0 <= hi))
save(pd.DataFrame(rows), "R11_block_length.csv")

# 2. seasons and leave-one-season-out -----------------------------------------------------------------
rows, loso = [], []
for a, b, lab in CONTRASTS:
    y, p1, p2, dd = aligned(a, b)
    season = dd.year
    for s in sorted(set(season)):
        m = season == s
        rows.append(dict(contrast=lab, season=int(s), n=int(m.sum()), events=int(y[m].sum()),
                         dNB=round(nb(y[m], p1[m]) - nb(y[m], p2[m]), 4),
                         TP_A=int(((p1[m] >= PT) & (y[m] == 1)).sum()), FP_A=int(((p1[m] >= PT) & (y[m] == 0)).sum()),
                         TP_B=int(((p2[m] >= PT) & (y[m] == 1)).sum()), FP_B=int(((p2[m] >= PT) & (y[m] == 0)).sum())))
        k = ~m; f = lambda i: nb(y[k][i], p1[k][i]) - nb(y[k][i], p2[k][i])
        lo, hi = boot_stat(f, int(k.sum()), 2000, BLOCK_GB, dd[k].values)
        loso.append(dict(contrast=lab, season_left_out=int(s), n=int(k.sum()), events=int(y[k].sum()),
                         dNB=round(f(np.arange(int(k.sum()))), 4), blk_lo=round(lo, 4), blk_hi=round(hi, 4)))
save(pd.DataFrame(rows), "R11_by_season.csv"); save(pd.DataFrame(loso), "R11_leave_one_season_out.csv")

# 3. episodes ---------------------------------------------------------------------------------------
def runs(dates, flag):
    """Maximal runs of flagged target dates that are consecutive calendar days."""
    t = pd.DatetimeIndex(dates)[flag]; out = []
    for d in t:
        if out and (d - out[-1][-1]).days == 1: out[-1].append(d)
        else: out.append([d])
    return out


rows = []
for key in ("proposed", "lagged", "cumheat", "season", "gam", "proposed_fc", "lagged_fc"):
    y, p_, d_ = R[key]; tgt = pd.DatetimeIndex(d_) + pd.Timedelta(days=L7); al = p_ >= PT
    alert_on = set(tgt[al]); eps = runs(tgt, y == 1); aeps = runs(tgt, al)
    red = set(tgt[y == 1])
    rows.append(dict(model=key, red_episodes=len(eps), episode_days=[len(e) for e in eps].__repr__(),
                     onset_warned=sum(e[0] in alert_on for e in eps), any_day_warned=sum(any(x in alert_on for x in e) for e in eps),
                     alert_episodes=len(aeps), false_alert_episodes=sum(not any(x in red for x in e) for e in aeps),
                     alert_days=int(al.sum()), forecast_days=len(y)))
save(pd.DataFrame(rows), "R11_episodes.csv")

# 4. Brier skill against training climatology ------------------------------------------------------------
fold_tab = pd.read_csv(os.path.join(OUT, "R1_fold_origins_thresholds.csv"))
rows = []
for L in LEADS:
    base = fold_tab[fold_tab.lead == L].set_index("fold")["train_base_rate"]
    for name in oof.model.unique():
        d = oof[(oof.model == name) & (oof.lead == L)].sort_values("date")
        if d.empty: continue
        clim = d.fold.map(base).values; y, p_ = d.y.values, d.p.values
        f = lambda i: 1 - np.mean((p_[i] - y[i]) ** 2) / np.mean((clim[i] - y[i]) ** 2)
        lo, hi = boot_stat(f, len(y), 2000, BLOCK_GB, d.date.values)
        rows.append(dict(lead=L, model=name, BSS_vs_training_climatology=round(f(np.arange(len(y))), 3), blk_lo=round(lo, 3), blk_hi=round(hi, 3)))
save(pd.DataFrame(rows), "R11_brier_skill.csv")

# 5. inner-threshold sensitivity --------------------------------------------------------------------------
P2, CB = add_crossbasis(P); MM = M.merge(P2[["date"] + CB], on="date")
TUNED = {"Proposed, C tuned": (M, FEATS, lambda: Tuned(base_logistic(), C_GRID, "logistic_C")),
         "GAM-style spline logistic": (M, GAM_COLS + SEASON, lambda: Tuned(gam_est(), C_GRID, "gam_C")),
         "DLNM-style lagged-temperature logistic": (MM, CB, lambda: Tuned(base_logistic(), C_GRID, "dlnm_C")),
         "Gradient boosting, tuned": (M, FEATS, lambda: Tuned(gbm_est(), GBM_GRID, "gbm"))}
rows = []; TUNE_LOG.clear()
for L in LEADS:
    yA, pA, dA = get(MODELS["proposed"], L)
    for name, (df, feats, fac) in TUNED.items():
        y, p_, f_, d_ = prospective_oof(df, feats, L, make_est=fac, hist=M, inner_thr=True, tag=name)
        base_ = get(name, L)
        r = paired_dnb(yA, pA, dA, y, p_, d_); r.update(lead=L, comparator=name, inner_threshold="re-estimated at each inner origin")
        r0 = paired_dnb(yA, pA, dA, *base_); rows.append(r)
        rows.append(dict(lead=L, comparator=name, inner_threshold="outer fold threshold (primary)", **{k: r0[k] for k in ("n", "events", "dNB", "blk_lo", "blk_hi")}))
save(pd.DataFrame(rows), "R11_inner_threshold.csv")
it = pd.DataFrame(TUNE_LOG)
save(it.groupby("model").agg(searches=("default_used", "size"), defaults=("default_used", "sum")).reset_index(), "R11_inner_threshold_tuning_fallbacks.csv")

# 6. calibration comparison and fallbacks --------------------------------------------------------------
r2 = pd.read_csv(os.path.join(OUT, "R2_validation_sensitivity.csv"))
r2 = r2[(r2.lead == L7) & (r2.pt.astype(str).str.startswith("p_t = 0.10"))]
lg1 = pd.read_csv(os.path.join(OUT, "R1_calibration_log.csv")); lg2 = pd.read_csv(os.path.join(OUT, "R2_calibration_log.csv"))
lg1 = lg1[(lg1.lead == L7) & (lg1.tag == MODELS["proposed"])]
lg2 = lg2[(lg2.lead == L7) & lg2.method.isin(["platt_temporal", "isotonic_temporal"])]
treat_all = nb(R["proposed"][0], np.ones(len(R["proposed"][0])))
CAL = [("Primary", "Platt, 3-fold stratified cross-fitting (primary)", "no", lg1),
       ("Calibration: platt_temporal", "Platt, time-ordered split", "yes", lg2[lg2.method == "platt_temporal"]),
       ("Calibration: isotonic_temporal", "Isotonic, time-ordered split", "yes", lg2[lg2.method == "isotonic_temporal"]),
       ("Calibration: none", "None (uncalibrated)", "-", None)]
rows = []
for key, lab, tord, lg in CAL:
    d = r2[r2.config.str.startswith(key)].set_index("comparator")
    fb = "-" if lg is None else f"{int((~lg.calibrated.astype(bool)).sum())} of {len(lg)} fits"
    first = d.iloc[0]
    rows.append(dict(calibration=lab, time_ordered=tord, uncalibrated_fallbacks=fb, AP=round(first.AUPRC, 3), NB=round(first.NB, 4),
                     NB_minus_treat_all=round(first.NB - treat_all, 4),
                     **{f"dNB_vs_{c.replace(' ', '_')}": f"{d.loc[c, 'dNB']:+.3f} ({d.loc[c, 'blk_lo']:.3f} to {d.loc[c, 'blk_hi']:.3f})"
                        for c in ("lagged Tmax", "seasonality only")}))
save(pd.DataFrame(rows), "R11_calibration_comparison.csv")
tl = pd.read_csv(os.path.join(OUT, "R1_tuning_log.csv"))
DEFAULTS = {"logistic_C": "C = 0.5", "gam_C": "C = 0.5", "dlnm_C": "C = 0.5",
            "gbm": "depth 3, 100 trees, learning rate 0.1 (scikit-learn defaults)"}
tf = tl.groupby("model").agg(searches=("default_used", "size"), defaults=("default_used", "sum")).reset_index()
tf["default_setting"] = tf.model.map(DEFAULTS)
save(tf, "R11_tuning_fallbacks.csv")
for f in ("R11_block_length.csv", "R11_by_season.csv", "R11_leave_one_season_out.csv", "R11_episodes.csv",
          "R11_inner_threshold.csv", "R11_calibration_comparison.csv", "R11_tuning_fallbacks.csv", "R11_brier_skill.csv"):
    print("\n==", f); print(pd.read_csv(os.path.join(OUT, f)).to_string(index=False))
