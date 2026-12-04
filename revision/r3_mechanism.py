"""Revision analysis 3 (exploratory, labelled as such in the manuscript):
where does week-ahead decision value come from?

 (a) seasonal-timing vs temperature decomposition (already in R1; summarised here);
 (b) acclimatisation proxy: cumulative heat-degree since 1 May of the same year
     (replaces the calendar harmonics with a physically interpretable quantity);
 (c) perfect-prognosis upper bound: observed temperature on the target day t+L used as
     if it were a forecast, with Gaussian error added (sd 1, 2, 3 degC) to mimic
     imperfect medium-range forecasts. This bounds what integrating a numerical weather
     forecast could add; it is not an operational result.

Run: python revision/r3_mechanism.py
"""
import numpy as np, pandas as pd
from common import *

rng = np.random.default_rng(SEED)
Pp = P.copy()
yr = Pp["date"].dt.year
since_may = Pp["date"] >= pd.to_datetime(yr.astype(str) + "-05-01")
Pp["heat_season_todate"] = np.log1p(Pp["heat_deg"].where(since_may, 0).groupby(yr).cumsum())
for L in LEADS:
    Pp[f"fut{L}_tmax"] = Pp["cet_max"].shift(-L)
    Pp[f"fut{L}_cum3"] = Pp["heat_deg"].rolling(3, min_periods=1).sum().shift(-L)
MX = M.merge(Pp[["date", "heat_season_todate"] + [c for c in Pp.columns if c.startswith("fut")]], on="date", how="left")

NOSEASON = [c for c in FEATS if c not in ("sin_doy", "cos_doy")]
rows = []
def run(name, feats, L, df=MX):
    y, p_, f_, d_ = prospective_oof(df, feats, L, hist=M)
    s = summarise(y, p_, B=1000); s.update(model=name, lead=L); rows.append(s)
    return y, p_, d_

for L in LEADS:
    yA, pA, dA = run("Proposed (temperature + calendar)", FEATS, L)
    run("Seasonality only", ["sin_doy", "cos_doy"], L)
    yC, pC, dC = run("Temperature + acclimatisation proxy (no calendar)", NOSEASON + ["heat_season_todate"], L)
    run("Acclimatisation proxy only", ["heat_season_todate"], L)
    fut = [f"fut{L}_tmax", f"fut{L}_cum3"]
    yP, pP, dP = run("Perfect-prognosis: proposed + target-day temperature", FEATS + fut, L)
    for sd in (1.0, 2.0, 3.0):
        D = MX.copy()
        noise = rng.normal(0, sd, len(D))
        D[f"fut{L}_tmax"] = D[f"fut{L}_tmax"] + noise
        D[f"fut{L}_cum3"] = D[f"fut{L}_cum3"] + np.clip(noise, 0, None)
        run(f"Imperfect prognosis (sd {sd:.0f} degC)", FEATS + fut, L, df=D)
    r = paired_dnb(yP, pP, dP, yA, pA, dA, B=1000)
    print(f"L={L} perfect-prognosis dNB vs proposed {r['dNB']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]")
    r2 = paired_dnb(yC, pC, dC, yA, pA, dA, B=1000)
    print(f"L={L} acclimatisation-vs-calendar dNB {r2['dNB']:+.4f} [{r2['lo']:+.4f},{r2['hi']:+.4f}]")
out = pd.DataFrame(rows)
save(out, "R3_mechanism.csv")
print(out[["lead", "model", "AUPRC", "AUPRC_lo", "AUPRC_hi", "NB", "cal_slope"]].to_string())
