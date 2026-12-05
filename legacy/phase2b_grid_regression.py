"""
F4 — Phase 2b: grid target REFRAME (rare binary -> continuous regression)
Applies: research-baseline-builder (baseline ladder + leakage guardrails) + scikit-learn
(leakage-safe Pipelines, TimeSeriesSplit, persistence skill-score).

Rationale (from Phase 2): GB summer extreme-margin events are too rare (3 test positives)
to classify. Reframe the grid side as a CONTINUOUS daily target with heat-responsive
variance every day:
    primary   grid demand  (nd_peak)     -- cooling load rises with heat
    secondary grid margin  (grid_surplus)-- system headroom

First a scientific check that the coupling even exists WITHIN summer (the annual
cet~demand corr was -0.33 only because GB is winter-peaking). Then a baseline ladder:
    sanity      : persistence (y_t) and seasonal-naive (y_{t-7})
    interpretable: Ridge on known-at-t features (leakage-safe pipeline)
    strong      : HistGradientBoosting regressor
scored by R2, MAE, and SKILL vs persistence (1 - MSE_model/MSE_persist).

Outputs: data/phase2b_grid_regression.csv, data/phase2b_report.txt
"""
import os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from scipy.stats import pearsonr, spearmanr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from phase0_data_audit import DATA_DIR
from phase1_align_split import make_supervised, temporal_split

LEADS = (1, 3, 7)
GRID_TARGETS = [("nd_peak", "grid demand (MW)"), ("grid_surplus", "grid margin (MW)")]

def feats_of(df):
    lags = [c for c in df.columns if any(c.endswith(f"lag{L}") for L in (1, 2, 3, 7))]
    extra = [c for c in ["sin_doy", "cos_doy", "heat_cum3", "heat_cum7", "heatwave_flag"] if c in df.columns]
    return lags + extra

def coupling_within_summer(p):
    """Does hotter -> higher demand WITHIN summer, once day-of-week + trend removed?"""
    d = p.dropna(subset=["cet_max", "nd_peak"]).copy()
    r_raw, p_raw = pearsonr(d["cet_max"], d["nd_peak"])
    # remove weekly cycle + smooth seasonal trend, then correlate residuals
    d["dow"] = d["date"].dt.dayofweek
    dow_mean = d.groupby("dow")["nd_peak"].transform("mean")
    trend = d["nd_peak"].rolling(14, min_periods=3, center=True).mean()
    resid_demand = d["nd_peak"] - dow_mean - (trend - d["nd_peak"].mean())
    resid_heat = d["cet_max"] - d["cet_max"].rolling(14, min_periods=3, center=True).mean()
    m = resid_demand.notna() & resid_heat.notna()
    r_adj, p_adj = pearsonr(resid_heat[m], resid_demand[m])
    return dict(r_raw=r_raw, p_raw=p_raw, r_adj=r_adj, p_adj=p_adj, n=int(m.sum()))

def ladder(sup, target, feats):
    tr, te = temporal_split(sup, target)
    if len(te) < 8:
        return None
    ytr, yte = tr[target].values, te[target].values
    out = {}
    # sanity baselines use the target's own recent value (persistence / seasonal-naive)
    persist = te[f"{target}_t"].values if f"{target}_t" in te else np.full(len(te), np.nan)
    persist = np.where(np.isfinite(persist), persist, ytr.mean())   # fill gaps w/ train mean
    mse_persist = mean_squared_error(yte, persist)
    out["persistence"] = dict(R2=r2_score(yte, persist), MAE=mean_absolute_error(yte, persist), skill=0.0)
    for name, est in [("ridge", Pipeline([("imp", SimpleImputer(strategy="median")),
                                          ("sc", StandardScaler()), ("m", Ridge(alpha=5.0))])),
                      ("gbr", Pipeline([("imp", SimpleImputer(strategy="median")),
                                        ("m", HistGradientBoostingRegressor(max_depth=3, max_iter=250,
                                             learning_rate=0.05, l2_regularization=1.0))]))]:
        est.fit(tr[feats], ytr)
        pred = est.predict(te[feats])
        mse = mean_squared_error(yte, pred)
        out[name] = dict(R2=r2_score(yte, pred), MAE=mean_absolute_error(yte, pred),
                         skill=1 - mse / mse_persist if mse_persist > 0 else np.nan)
    out["_n"] = (len(tr), len(te))
    return out

def main():
    p = pd.read_csv(os.path.join(DATA_DIR, "f4_model_table.csv"), parse_dates=["date"])
    p = p[p["date"].dt.month.isin([6, 7, 8, 9])].reset_index(drop=True)
    feats = feats_of(p)

    lines = []
    def log(s=""):
        print(s); lines.append(s)

    log("================ PHASE 2b — GRID REFRAME (continuous) ================")
    c = coupling_within_summer(p)
    log("Scientific check — heat -> demand coupling WITHIN summer:")
    log(f"  raw     Pearson r(cet_max, nd_peak) = {c['r_raw']:+.3f} (p={c['p_raw']:.1e})")
    log(f"  adjusted (remove day-of-week + 14d trend) r = {c['r_adj']:+.3f} "
        f"(p={c['p_adj']:.1e}, n={c['n']})")
    log("  => positive adjusted r confirms cooling-load coupling that the annual −0.33 masked."
        if c["r_adj"] > 0 else
        "  => coupling weak/absent even within summer — grid side is genuinely decoupled.")
    log("")

    rows = []
    for tgt, label in GRID_TARGETS:
        if tgt not in p:
            continue
        # add a persistence column (target value known at t)
        pp = p.copy(); pp[f"{tgt}_t"] = pp[tgt]
        allfeats = feats + [f"{tgt}_t"]
        log(f"### target: {tgt}  ({label})  — R2 / MAE / skill-vs-persistence")
        for lead in LEADS:
            sup = make_supervised(pp, allfeats, tgt, lead)
            res = ladder(sup, tgt, feats)
            if not res:
                log(f"  L={lead}: insufficient test rows"); continue
            for model in ("persistence", "ridge", "gbr"):
                r = res[model]
                log(f"  L={lead}d  {model:11s}  R2={r['R2']:+.3f}  MAE={r['MAE']:8.1f}  skill={r['skill']:+.3f}")
                rows.append(dict(target=tgt, lead=lead, model=model, n_test=res["_n"][1], **r))
            log("")

    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "phase2b_grid_regression.csv"), index=False)
    with open(os.path.join(DATA_DIR, "phase2b_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log("Saved: phase2b_grid_regression.csv")

if __name__ == "__main__":
    main()
