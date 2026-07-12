"""
F4 — Phase 2: siloed single-task baselines (the status quo to beat)

Two INDEPENDENT models — health-only and grid-only — trained on the leakage-honest
split (N9). These are the "separate communities on separate data" baseline that the
joint TSFM model (Phase 3) and the joint alert (Phase 5) must beat. The calibrated
logistic model also serves as the MARGINAL probability pi_H / pi_G for the joint alert.

Baselines per (target in {health_red, grid_red}) x (lead in {1,3,7} days):
  - climatology     : constant = training base rate (naive floor)
  - heat_state      : univariate model on cumulative heat  (the HHA temperature analogue, N12)
  - logreg          : L2 logistic regression on the 26 known-at-t features (calibrated marginal)
  - gbm             : histogram gradient boosting (stronger single-task baseline)

Warm season (Jun-Sep) only — the honest, hard test (WHICH summer day is red, not
just "summer > winter"). Metrics: AUROC, AUPRC (primary for rare events), Brier.

Outputs:
  data/phase2_metrics.csv     — one row per target x lead x model
  data/phase2_marginals.csv   — logreg test-set probabilities (feed the Phase 5 joint alert)
"""
import os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from phase0_data_audit import DATA_DIR
from phase1_align_split import make_supervised, temporal_split

LEADS = (1, 3, 7)
TARGETS = ("health_red", "grid_red")

def feature_cols(df):
    lags = [c for c in df.columns if any(c.endswith(f"lag{L}") for L in (1, 2, 3, 7))]
    extra = [c for c in ["sin_doy", "cos_doy", "heat_cum3", "heat_cum7", "heatwave_flag"] if c in df.columns]
    return lags + extra

def _metrics(y, p):
    out = {"auroc": np.nan, "auprc": np.nan, "brier": np.nan, "pos": int(y.sum())}
    if len(np.unique(y)) == 2:
        out["auroc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)
    out["brier"] = brier_score_loss(y, np.clip(p, 0, 1))
    return out

def fit_predict(model, Xtr, ytr, Xte):
    if model == "climatology":
        return np.full(len(Xte), ytr.mean())
    if model == "heat_state":
        col = "heat_cum3" if "heat_cum3" in Xtr else Xtr.columns[0]
        lr = LogisticRegression(max_iter=1000)
        lr.fit(Xtr[[col]], ytr)
        return lr.predict_proba(Xte[[col]])[:, 1]
    if model == "logreg":
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=2000, C=0.5)
        lr.fit(sc.transform(Xtr), ytr)
        return lr.predict_proba(sc.transform(Xte))[:, 1]
    if model == "gbm":
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                            learning_rate=0.05, l2_regularization=1.0)
        gb.fit(Xtr, ytr)
        return gb.predict_proba(Xte)[:, 1]
    raise ValueError(model)

def main():
    p = pd.read_csv(os.path.join(DATA_DIR, "f4_model_table.csv"), parse_dates=["date"])
    p = p[p["date"].dt.month.isin([6, 7, 8, 9])].reset_index(drop=True)   # warm season
    feats = feature_cols(p)

    rows, marg = [], []
    for tgt in TARGETS:
        if tgt not in p:
            continue
        for lead in LEADS:
            sup = make_supervised(p, feats, tgt, lead)
            # impute feature NaNs with train medians (computed after split to avoid leakage)
            tr, te = temporal_split(sup, tgt)
            if len(te) == 0 or te[tgt].sum() == 0:
                print(f"[skip] {tgt} L={lead}: test has no positives (n_test={len(te)})")
                continue
            med = tr[feats].median()
            Xtr, Xte = tr[feats].fillna(med), te[feats].fillna(med)
            ytr, yte = tr[tgt].astype(int), te[tgt].astype(int)
            for model in ("climatology", "heat_state", "logreg", "gbm"):
                pr = fit_predict(model, Xtr, ytr, Xte)
                m = _metrics(yte.values, pr)
                rows.append({"target": tgt, "lead": lead, "model": model,
                             "n_train": len(tr), "n_test": len(te),
                             "pos_test": m["pos"], "base_rate": round(ytr.mean(), 3),
                             "AUROC": m["auroc"], "AUPRC": m["auprc"], "Brier": m["brier"]})
                if model == "logreg":
                    marg.append(pd.DataFrame({"date": te["date"].values,
                                              "target": tgt, "lead": lead,
                                              "y": yte.values, "pi": pr}))

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(DATA_DIR, "phase2_metrics.csv"), index=False)
    if marg:
        pd.concat(marg).to_csv(os.path.join(DATA_DIR, "phase2_marginals.csv"), index=False)

    print("\n================ PHASE 2 — SILOED BASELINES ================")
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        for tgt in TARGETS:
            sub = met[met.target == tgt]
            if len(sub):
                print(f"\n### {tgt}  (base rate shown; primary metric = AUPRC for rare events)")
                print(sub[["lead", "model", "n_test", "pos_test", "AUPRC", "AUROC", "Brier"]]
                      .to_string(index=False))
    print("\nSaved: phase2_metrics.csv, phase2_marginals.csv")
    print("These logreg marginals (pi_H, pi_G) feed the Phase 5 joint alert; "
          "Phase 3 (TSFM joint model) must beat this AUPRC/Brier floor.")

if __name__ == "__main__":
    main()
