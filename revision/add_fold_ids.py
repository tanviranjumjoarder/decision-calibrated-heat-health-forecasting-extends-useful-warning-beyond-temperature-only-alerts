"""Add fold identifiers to the saved out-of-fold prediction files (run after r1-r10).

Great Britain: the fold of a forecast origin is the last fold (per lead) whose first test origin is on or
before it (folds from R1_fold_origins_thresholds.csv, the same expanding-window folds used by every script).
Spain: the fold is the test summer. Hold-out: a single frozen fit ("holdout_2026").
The prediction values are not changed. Idempotent.
"""
import os
import pandas as pd

RR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_revision")
F = pd.read_csv(os.path.join(RR, "R1_fold_origins_thresholds.csv"), parse_dates=["origin"])


def gb(name):
    p = os.path.join(RR, name)
    d = pd.read_csv(p, parse_dates=["date"]).drop(columns=["fold"], errors="ignore")
    out = []
    for L, g in d.groupby("lead", sort=False):
        f = F[F.lead == L].sort_values("origin")
        idx = f.origin.searchsorted(g.date, side="right") - 1
        assert (idx >= 0).all(), f"{name}: date before first fold origin at lead {L}"
        out.append(g.assign(fold=f.fold.to_numpy()[idx]))
    d = pd.concat(out).loc[d.index]
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    d.to_csv(p, index=False); print("fold ids:", name, d.groupby("lead").fold.nunique().to_dict())


for n in ["R1_oof_predictions.csv", "R4_oof_predictions.csv", "R9_oof_predictions.csv"]:
    gb(n)

p = os.path.join(RR, "R6_spain_oof_predictions.csv")
d = pd.read_csv(p, parse_dates=["monday"])
d["fold_test_summer"] = d.monday.dt.year; d["sample"] = "excl_test (primary)"
d["monday"] = d.monday.dt.strftime("%Y-%m-%d"); d.to_csv(p, index=False); print("fold ids: R6", sorted(d.fold_test_summer.unique()))

p = os.path.join(RR, "R10_holdout_predictions.csv")
d = pd.read_csv(p); d["fold"] = "holdout_2026"; d.to_csv(p, index=False); print("fold ids: R10")
