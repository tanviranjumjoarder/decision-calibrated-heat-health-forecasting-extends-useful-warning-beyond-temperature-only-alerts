"""
F4 — Phase 3a: rolling-origin CV harness (the fix mandated by the Phase 2c power analysis)

Single temporal holdouts gave AUPRC CIs like [0.56, 1.00] — useless for ranking.
Here we pool OUT-OF-FOLD predictions across rolling-origin (expanding-window) folds with
an embargo gap, then bootstrap a CI on the POOLED metric. This tightens estimates and is
the honest way to compare the Phase-2 siloed baselines (and, on Kaggle, the TSFM encoder).

Health target  -> classification (AUPRC pooled + 95% CI, Brier)
Grid target    -> regression (pooled R2 / MAE, skill vs persistence)

Output: data/phase3_rolling_cv.csv, data/phase3_rolling_report.txt
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, mean_absolute_error, mean_squared_error

from phase0_data_audit import DATA_DIR
from phase1_align_split import make_supervised

LEADS = (1, 3, 7)

def feats_of(df):
    lags = [c for c in df.columns if any(c.endswith(f"lag{L}") for L in (1, 2, 3, 7))]
    return lags + [c for c in ["sin_doy","cos_doy","heat_cum3","heat_cum7","heatwave_flag"] if c in df.columns]

def boot_ci(fn, y, p, B=3000, seed=0):
    rng = np.random.default_rng(seed); out=[]
    y, p = np.asarray(y), np.asarray(p)
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        try:
            if len(np.unique(y[i])) < 2 and fn.__name__ == "average_precision_score":
                continue
            out.append(fn(y[i], p[i]))
        except Exception:
            continue
    return (np.percentile(out,2.5), np.percentile(out,97.5)) if out else (np.nan, np.nan)

def rolling_oof(sup, target, feats, kind, n_splits=5, embargo=7):
    """Expanding-window rolling-origin CV; return pooled (dates, y, pred)."""
    sup = sup.sort_values("date").reset_index(drop=True)
    tss = TimeSeriesSplit(n_splits=n_splits, gap=embargo)
    Y, P, preds_persist = [], [], []
    for tr_idx, te_idx in tss.split(sup):
        tr, te = sup.iloc[tr_idx], sup.iloc[te_idx]
        ytr, yte = tr[target].values, te[target].values
        if kind == "clf" and len(np.unique(ytr)) < 2:
            continue
        if kind == "clf":
            est = Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler()),
                            ("m",LogisticRegression(max_iter=2000,C=0.5))])
            est.fit(tr[feats], ytr); pr = est.predict_proba(te[feats])[:,1]
        else:
            est = Pipeline([("imp",SimpleImputer(strategy="median")),
                            ("m",HistGradientBoostingRegressor(max_depth=3,max_iter=250,
                                 learning_rate=0.05,l2_regularization=1.0))])
            est.fit(tr[feats], ytr); pr = est.predict(te[feats])
            preds_persist.extend(te[f"{target}_t"].fillna(np.nanmean(ytr)).values if f"{target}_t" in te else [np.mean(ytr)]*len(te))
        Y.extend(yte); P.extend(pr)
    return np.array(Y), np.array(P), np.array(preds_persist)

def main():
    p = pd.read_csv(os.path.join(DATA_DIR,"f4_model_table.csv"), parse_dates=["date"])
    p = p[p["date"].dt.month.isin([6,7,8,9])].reset_index(drop=True)
    feats = feats_of(p)
    rows, L = [], []
    def log(s=""):
        print(s); L.append(s)

    log("================ PHASE 3a — ROLLING-ORIGIN CV (pooled OOF) ================")
    log("Health red-day (classification) — pooled AUPRC across 5 rolling folds + 95% CI:")
    for lead in LEADS:
        sup = make_supervised(p, feats, "health_red", lead)
        y, pr, _ = rolling_oof(sup, "health_red", feats, "clf")
        if len(y)==0 or y.sum()<2:
            log(f"  L={lead}: too few pooled positives"); continue
        ap = average_precision_score(y, pr); lo,hi = boot_ci(average_precision_score,y,pr)
        base = y.mean(); br = brier_score_loss(y, np.clip(pr,0,1))
        log(f"  L={lead}d  pooled n={len(y)}  pos={int(y.sum())}  base={base:.3f}  "
            f"AUPRC={ap:.3f} [{lo:.3f},{hi:.3f}]  lift×base={ap/base:.1f}  Brier={br:.3f}")
        rows.append(dict(target="health_red",lead=lead,n=len(y),pos=int(y.sum()),
                         AUPRC=ap,ci_lo=lo,ci_hi=hi,Brier=br))
    log("")
    log("Grid demand nd_peak (regression) — pooled skill vs persistence:")
    pp = p.copy(); pp["nd_peak_t"] = pp["nd_peak"]
    for lead in LEADS:
        sup = make_supervised(pp, feats+["nd_peak_t"], "nd_peak", lead)
        y, pr, per = rolling_oof(sup, "nd_peak", feats, "reg")
        if len(y)==0:
            log(f"  L={lead}: no folds"); continue
        mse_m = mean_squared_error(y,pr); mse_p = mean_squared_error(y,per) if len(per)==len(y) else np.nan
        skill = 1 - mse_m/mse_p if mse_p and mse_p>0 else np.nan
        log(f"  L={lead}d  pooled n={len(y)}  R2={r2_score(y,pr):+.3f}  MAE={mean_absolute_error(y,pr):.0f}  "
            f"skill-vs-persist={skill:+.3f}")
        rows.append(dict(target="nd_peak",lead=lead,n=len(y),R2=r2_score(y,pr),
                         MAE=mean_absolute_error(y,pr),skill=skill))
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR,"phase3_rolling_cv.csv"), index=False)
    with open(os.path.join(DATA_DIR,"phase3_rolling_report.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(L))
    log("\nSaved phase3_rolling_cv.csv — this is the baseline floor the TSFM encoder must beat.")

if __name__ == "__main__":
    main()
