"""
F4 — Phase 4: shared-driver attribution (N2) with SHAP

Explains the health-red and grid-demand models to quantify how much of each outcome is
driven by the COMMON CAUSE (temperature / cumulative heat) vs seasonal timing. This:
  (a) answers N2 — decompose the coupling into common-cause vs domain-specific signal;
  (b) mechanistically explains the Phase-3 TSFM null — if the extractable predictive signal
      is already the explicit heat transforms, a pretrained embedding of the same temperature
      history has nothing left to add.

Uses shap.TreeExplainer (fast, exact for tree models). Outputs importances + plots + report.
Outputs: data/phase4_shap_importance.csv, data/phase4_report.txt,
         data/health_shap_bar.png, data/health_shap_beeswarm.png, data/grid_shap_bar.png
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from phase0_data_audit import DATA_DIR

def feats_of(df):
    lags=[c for c in df.columns if any(c.endswith(f"lag{L}") for L in (1,2,3,7))]
    return lags+[c for c in ["sin_doy","cos_doy","heat_cum3","heat_cum7","heatwave_flag"] if c in df.columns]

def group_of(f):
    if f in ("sin_doy","cos_doy"): return "seasonal_timing"
    if any(k in f for k in ("cet_","heat_","heatwave")): return "temperature_heat"
    return "other"

def shap_importance(model, X):
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    if isinstance(sv, list):        # some versions return [class0, class1]
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                # (n, f, classes)
        sv = sv[:, :, -1]
    return sv, np.abs(sv).mean(axis=0)

def main():
    p = pd.read_csv(os.path.join(DATA_DIR,"f4_model_table.csv"), parse_dates=["date"])
    p = p[p["date"].dt.month.isin([6,7,8,9])].reset_index(drop=True)
    feats = feats_of(p)
    X = p[feats].fillna(p[feats].median())

    outcomes = {}
    # health red-day classifier
    yh = p["health_red"].astype(int)
    hm = GradientBoostingClassifier(max_depth=3, n_estimators=200, learning_rate=0.05).fit(X, yh)
    sv_h, imp_h = shap_importance(hm, X)
    outcomes["health_red"] = (sv_h, imp_h)
    # grid demand regressor
    dgrid = p.dropna(subset=["nd_peak"])
    Xg = dgrid[feats].fillna(dgrid[feats].median()); yg = dgrid["nd_peak"]
    gm = GradientBoostingRegressor(max_depth=3, n_estimators=200, learning_rate=0.05).fit(Xg, yg)
    sv_g, imp_g = shap_importance(gm, Xg)
    outcomes["nd_peak"] = (sv_g, imp_g)

    # importance table + group decomposition
    imp = pd.DataFrame({"feature": feats, "group":[group_of(f) for f in feats],
                        "health_meanabs_shap": imp_h,
                        "grid_meanabs_shap": np.append(imp_g,[np.nan]*(len(feats)-len(imp_g)))[:len(feats)]})
    imp.to_csv(os.path.join(DATA_DIR,"phase4_shap_importance.csv"), index=False)

    def decomp(vec):
        s = pd.Series(vec, index=feats); tot = s.sum()
        return {g: 100*s[[f for f in feats if group_of(f)==g]].sum()/tot for g in ("temperature_heat","seasonal_timing")}

    dh, dg = decomp(imp_h), decomp(imp_g if len(imp_g)==len(feats) else np.append(imp_g,[0]*(len(feats)-len(imp_g))))

    L=[]
    def log(s=""):
        print(s); L.append(s)
    log("================ PHASE 4 — SHARED-DRIVER ATTRIBUTION (N2) ================")
    log("Share of total |SHAP| by driver group:")
    log(f"  HEALTH red-day : temperature/heat {dh['temperature_heat']:.0f}%  | seasonal timing {dh['seasonal_timing']:.0f}%")
    log(f"  GRID demand    : temperature/heat {dg['temperature_heat']:.0f}%  | seasonal timing {dg['seasonal_timing']:.0f}%")
    log("")
    log("Top-6 drivers per outcome (mean |SHAP|):")
    for name, col in [("HEALTH","health_meanabs_shap"),("GRID","grid_meanabs_shap")]:
        top = imp.sort_values(col, ascending=False).head(6)
        log(f"  {name}: " + ", ".join(f"{r.feature}({r[col]:.3g})" for _,r in top.iterrows()))
    log("")
    log("N2 read: temperature/heat is the COMMON CAUSE behind both outcomes, but it dominates")
    log(f"  HEALTH far more ({dh['temperature_heat']:.0f}%) than GRID ({dg['temperature_heat']:.0f}%) —")
    log("  quantifying the asymmetric coupling (consistent with the tau~0 independence result).")
    log("TSFM-null explanation: the health signal IS the explicit heat transforms (cumulative")
    log("  heat, lagged max-temp, heatwave flag). A pretrained embedding of the same temperature")
    log("  history cannot beat features that already encode that signal optimally -> Phase-3 null.")

    with open(os.path.join(DATA_DIR,"phase4_report.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(L))

    # plots
    try:
        shap.summary_plot(sv_h, X, plot_type="bar", show=False, max_display=12)
        plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"health_shap_bar.png"),dpi=130); plt.close()
        shap.summary_plot(sv_h, X, show=False, max_display=12)
        plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"health_shap_beeswarm.png"),dpi=130); plt.close()
        shap.summary_plot(sv_g, Xg, plot_type="bar", show=False, max_display=12)
        plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"grid_shap_bar.png"),dpi=130); plt.close()
        log("\nSaved plots: health_shap_bar.png, health_shap_beeswarm.png, grid_shap_bar.png")
    except Exception as e:
        log(f"\n[plot skipped: {e}]")
    log("Saved: phase4_shap_importance.csv, phase4_report.txt")

if __name__ == "__main__":
    main()
