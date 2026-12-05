"""Revision analysis 2: sensitivity of discrimination and of the 7-day net-benefit difference
to validation choices (outcome-publication delay, calibration method, threshold construction,
decision threshold, number of folds, embargo, event definition, outcome definition,
season-forward validation). Every configuration keeps the protocol of common.py except the
one factor being varied. These are correlated re-analyses of the same few events, not
independent replications.

Run: python revision/r2_sensitivity.py
"""
import numpy as np, pandas as pd
from common import *

BASE = dict(calib="platt_cv3", q=0.90, k=5, gap=7, fold_mode="rolling", threshold_mode="expanding", target="ed_excess", delay=DELAY)
CONFIGS = [("Primary (designated model; origin-specific threshold; 7-day publication delay; p_t = 0.10)", {})]
CONFIGS += [(f"Publication delay: {g} day{'s' if g > 1 else ''}", dict(delay=g)) for g in (1, 3, 14)]
CONFIGS += [(f"Calibration: {c}", dict(calib=c)) for c in ("platt_temporal", "isotonic_temporal", "none")]
CONFIGS += [(f"Folds: k = {k}", dict(k=k)) for k in (3, 4, 6, 8)]
CONFIGS += [("Folds: season-forward (2024->2025, 2024-25->2026)", dict(fold_mode="season"))]
CONFIGS += [(f"Outer gap: {g} rows", dict(gap=g)) for g in (0, 14)]
CONFIGS += [(f"Event definition: top {int(round((1-q)*100))}%", dict(q=q)) for q in (0.85, 0.95)]
CONFIGS += [("Outcome: raw ED count (no UKHSA baseline)", dict(target="ed_heat_count"))]
CONFIGS += [("Threshold: full-sample (retrospective, as submitted)", dict(threshold_mode="full"))]
PTS = [("p_t = 0.10 (primary)", 0.10), ("p_t = 0.05", 0.05), ("p_t = 0.15", 0.15), ("p_t = 0.20", 0.20)]
COMP = {"lagged Tmax": TMAX_LAGS, "Tmax + cumulative heat": CUMHEAT, "all temperature features": TEMP_STRONG,
        "seasonality only": SEASON}

rows = []
for cname, kw in CONFIGS:
    cfg = {**BASE, **kw}
    for L in LEADS:
        yA, pA, fA, dA = prospective_oof(M, FEATS, L, hist=M, **cfg)
        if len(yA) == 0 or yA.sum() < 2: continue
        base = dict(config=cname, lead=L, n=len(yA), events=int(yA.sum()), AUPRC=round(ap(yA, pA), 3), NB=round(nb(yA, pA), 4))
        for bname, feats in COMP.items():
            yB, pB, fB, dB = prospective_oof(M, feats, L, hist=M, **cfg)
            ptlist = PTS if cname.startswith("Primary") else PTS[:1]
            for ptn, pt in ptlist:
                r = paired_dnb(yA, pA, dA, yB, pB, dB, pt=pt)
                rows.append({**base, "comparator": bname, "pt": ptn, "AUPRC_comp": round(ap(yB, pB), 3),
                             **{k: r[k] for k in ("dNB", "lo", "hi", "blk_lo", "blk_hi")}})
        print(cname, L, base["AUPRC"], [(r["comparator"], r["dNB"], r["blk_lo"], r["blk_hi"]) for r in rows[-4:]], flush=True)

# decision threshold set at each fold's training base rate (data-driven, still origin-fixed)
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
        f = lambda i: nbv(yA[i], pA[i], ptv[i]) - nbv(yB[i], pB[i], ptv[i])
        lo, hi = boot_stat(f, len(yA))
        blo, bhi = boot_stat(f, len(yA), block=BLOCK_GB, dates=dA)
        rows.append(dict(config="Decision threshold = training base rate of each fold", lead=L, n=len(yA),
                         events=int(yA.sum()), AUPRC=round(ap(yA, pA), 3), comparator=bname, pt="train base rate",
                         AUPRC_comp=round(ap(yB, pB), 3), dNB=round(f(np.arange(len(yA))), 4), lo=round(lo, 4), hi=round(hi, 4),
                         blk_lo=round(blo, 4), blk_hi=round(bhi, 4)))
save(pd.DataFrame(rows), "R2_validation_sensitivity.csv")
save(pd.DataFrame(CAL_LOG), "R2_calibration_log.csv")
