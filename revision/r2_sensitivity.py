"""Revision analysis 2: sensitivity of discrimination and of the 7-day net-benefit
difference to validation choices (calibration method, threshold construction, decision
threshold, number of folds, embargo, event definition, outcome definition, season-forward
validation). Every configuration keeps the prospective rules of common.py except the one
factor being varied.

Run: python revision/r2_sensitivity.py
"""
import numpy as np, pandas as pd
from common import *

BASE = dict(calib="platt_cv3", q=0.90, k=5, gap=7, fold_mode="rolling", threshold_mode="expanding", target="ed_excess")
CONFIGS = [("Primary (pre-specified model; prospective threshold; p_t = 0.10)", {})]
CONFIGS += [(f"Calibration: {c}", dict(calib=c)) for c in ("platt_temporal", "isotonic_temporal", "none")]
CONFIGS += [(f"Folds: k = {k}", dict(k=k)) for k in (3, 4, 6, 8)]
CONFIGS += [("Folds: season-forward (2024->2025, 2024-25->2026)", dict(fold_mode="season"))]
CONFIGS += [(f"Embargo: {g} days", dict(gap=g)) for g in (0, 14)]
CONFIGS += [(f"Event definition: top {int(round((1-q)*100))}%", dict(q=q)) for q in (0.85, 0.95)]
CONFIGS += [("Outcome: raw ED count (no UKHSA baseline)", dict(target="ed_heat_count"))]
CONFIGS += [("Threshold: full-sample (retrospective, as submitted)", dict(threshold_mode="full"))]
PTS = [("p_t = 0.10 (primary)", 0.10), ("p_t = 0.05", 0.05), ("p_t = 0.15", 0.15), ("p_t = 0.20", 0.20)]
COMP = {"lagged Tmax": TMAX_LAGS, "Tmax + cumulative heat": CUMHEAT, "all temperature features": TEMP_STRONG}

rows = []
for cname, kw in CONFIGS:
    cfg = {**BASE, **kw}
    for L in LEADS:
        yA, pA, fA, dA = prospective_oof(M, FEATS, L, hist=M, **cfg)
        if len(yA) == 0 or yA.sum() < 2: continue
        base = dict(config=cname, lead=L, n=len(yA), events=int(yA.sum()), AUPRC=round(ap(yA, pA), 3))
        for bname, feats in COMP.items():
            yB, pB, fB, dB = prospective_oof(M, feats, L, hist=M, **cfg)
            ptlist = PTS if cname.startswith("Primary") else PTS[:1]
            for ptn, pt in ptlist:
                r = paired_dnb(yA, pA, dA, yB, pB, dB, pt=pt, B=1000)
                rows.append({**base, "comparator": bname, "pt": ptn, "AUPRC_comp": round(ap(yB, pB), 3),
                             **{k: r[k] for k in ("dNB", "lo", "hi", "blk_lo", "blk_hi")}})
        print(cname, L, base["AUPRC"], [(r["comparator"], r["dNB"], r["lo"], r["hi"]) for r in rows[-3:]])

# decision threshold set at each fold's training base rate (prospective, data-driven)
for L in LEADS:
    out = {}
    for nm, feats in {"A": FEATS, **COMP}.items():
        y, p_, f_, d_, meta = prospective_oof(M, feats, L, hist=M, return_meta=True, **BASE)
        ptm = meta.dropna(subset=["train_base_rate"]).set_index("fold")["train_base_rate"]
        out[nm] = (y, p_, f_.astype(int), d_, ptm)
    yA, pA, fA, dA, ptm = out["A"]; ptv = ptm.reindex(fA).values
    def nbv(y, p_, pt): pred = p_ >= pt; return np.mean(pred & (y == 1)) - np.mean((pred & (y == 0))*pt/(1-pt))
    for bname in COMP:
        yB, pB, fB, dB, _ = out[bname]
        assert (dA == dB).all()
        obs = nbv(yA, pA, ptv) - nbv(yB, pB, ptv)
        lo, hi = boot_stat(lambda i: nbv(yA[i], pA[i], ptv[i]) - nbv(yB[i], pB[i], ptv[i]), len(yA), B=1000)
        blo, bhi = boot_stat(lambda i: nbv(yA[i], pA[i], ptv[i]) - nbv(yB[i], pB[i], ptv[i]), len(yA), B=1000, block=14)
        rows.append(dict(config="Decision threshold = training base rate of each fold", lead=L, n=len(yA),
                         events=int(yA.sum()), AUPRC=round(ap(yA, pA), 3), comparator=bname, pt="train base rate",
                         AUPRC_comp=round(ap(yB, pB), 3), dNB=round(obs, 4), lo=round(lo, 4), hi=round(hi, 4),
                         blk_lo=round(blo, 4), blk_hi=round(bhi, 4)))
save(pd.DataFrame(rows), "R2_validation_sensitivity.csv")
