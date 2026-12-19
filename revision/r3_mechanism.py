"""Revision analysis 3 (exploratory): where does week-ahead decision value come from, and what
would forecast temperature add?

 (a) seasonal timing vs temperature (summarised from the same protocol);
 (b) acclimatisation proxy: log cumulative heat-degree since 1 May of the same year, replacing
     the calendar harmonics (a predictive comparison, not a causal test);
 (c) ARCHIVED numerical forecasts (forecasts.py; Open-Meteo Previous Runs, mapped to HadCET with
     a map fitted before the study): forecast Tmax of the target day, forecast 3-day heat sum
     ending on the target day, built from the forecast trajectory issued at the origin. The same
     forecast inputs are given to the proposed model and to the lagged-Tmax alert;
 (d) ORACLE perfect prognosis: observed target-day Tmax and 3-day heat sum (an upper bound that
     no forecaster has; labelled as such);
 (e) SYNTHETIC forecast error: for each origin, a full forecast trajectory for days t+1..t+L is
     generated as observed Tmax plus AR(1)-correlated Gaussian errors (lag-1 correlation 0.7)
     whose standard deviation grows with lead as sd * sqrt(k / L) (sd = 1, 2, 3 degC at the target
     day); the 3-day heat sum is recomputed from that trajectory and observed days <= t.
     20 independent error draws per setting; mean and 2.5-97.5 percentile range reported.

Run: python revision/r3_mechanism.py
"""
import numpy as np, pandas as pd
from common import *
from forecasts import forecast_features, forecast_skill
from models import Tuned, C_GRID, GAM_COLS, add_crossbasis, gam_est

Pp = P.copy()
yr = Pp["date"].dt.year
since_may = Pp["date"] >= pd.to_datetime(yr.astype(str) + "-05-01")
Pp["heat_season_todate"] = np.log1p(Pp["heat_deg"].where(since_may, 0).groupby(yr).cumsum())
obs = Pp.set_index("date")["cet_max"]
for L in LEADS:
    Pp[f"or_tmax_{L}"] = Pp["cet_max"].shift(-L)
    Pp[f"or_cum3_{L}"] = Pp["heat_deg"].rolling(3, min_periods=1).sum().shift(-L)
FC = forecast_features(P)
P2, CB = add_crossbasis(P)
MX = M.merge(Pp[["date", "heat_season_todate"] + [c for c in Pp.columns if c.startswith("or_")]], on="date", how="left") \
      .merge(FC, on="date", how="left").merge(P2[["date"] + CB], on="date", how="left")
save(pd.concat([forecast_skill(P, FC, origins=M["date"]), forecast_skill(P, FC)], ignore_index=True)
     .assign(map_a=FC.attrs["map"]["a"], map_b=FC.attrs["map"]["b"], map_n=FC.attrs["map"]["n"]), "R3_forecast_skill.csv")

NOSEASON = [c for c in FEATS if c not in SEASON]
rows, drows, oofs = [], [], []


def run(name, feats, L, df=MX, keep=True, make_est=None):
    kw = dict(make_est=make_est, tag=name) if make_est else {}
    y, p_, f_, d_ = prospective_oof(df, feats, L, hist=M, **kw)
    if keep:
        s = summarise(y, p_, d_); s.update(model=name, lead=L); rows.append(s)
        oofs.append(pd.DataFrame(dict(model=name, lead=L, date=pd.to_datetime(d_), y=y, p=p_, fold=f_)))
    return y, p_, d_


def contrast(L, a, b, an, bn):
    r = paired_dnb(*a, *b); r.update(lead=L, contrast=f"[{an}] minus [{bn}]"); drows.append(r)


rng = np.random.default_rng(SEED)
for L in LEADS:
    A = run("Proposed (temperature + calendar)", FEATS, L)
    S = run("Seasonality only", SEASON, L)
    T = run("Temp-only: lagged Tmax", TMAX_LAGS, L)
    C = run("Temperature + acclimatisation proxy (no calendar)", NOSEASON + ["heat_season_todate"], L)
    run("Acclimatisation proxy only", ["heat_season_todate"], L)
    fcf = [f"fc_tmax_{L}", f"fc_cum3_{L}"]
    AF = run("Archived forecast: proposed + forecast", FEATS + fcf, L)
    TF = run("Archived forecast: lagged Tmax + forecast", TMAX_LAGS + fcf, L)
    # post hoc (added after review): same forecast features, all 15 temperature predictors, no seasonal harmonics
    TA = run("Archived forecast: all temperature + forecast (no seasonality)", TEMP_STRONG + fcf, L)
    SF = run("Archived forecast: seasonality + forecast", SEASON + fcf, L)
    GF = run("Archived forecast: GAM-style + forecast", GAM_COLS + SEASON + fcf, L,
             make_est=lambda: Tuned(gam_est(extra=fcf), C_GRID, "gam_C_fc"))
    DF = run("Archived forecast: DLNM-style + forecast", CB + fcf, L,
             make_est=lambda: Tuned(base_logistic(), C_GRID, "dlnm_C_fc"))
    orc = [f"or_tmax_{L}", f"or_cum3_{L}"]
    AO = run("ORACLE perfect prognosis: proposed + observed target-day temperature", FEATS + orc, L)
    contrast(L, C, A, "acclimatisation proxy", "proposed")
    contrast(L, AF, A, "proposed + archived forecast", "proposed")
    contrast(L, AF, TF, "proposed + archived forecast", "lagged Tmax + archived forecast")
    contrast(L, TF, T, "lagged Tmax + archived forecast", "lagged Tmax")
    contrast(L, SF, S, "seasonality + archived forecast", "seasonality only")
    contrast(L, AF, SF, "proposed + archived forecast", "seasonality + archived forecast")
    contrast(L, AF, GF, "proposed + archived forecast", "GAM-style + archived forecast")
    contrast(L, AF, DF, "proposed + archived forecast", "DLNM-style + archived forecast")
    contrast(L, AO, A, "ORACLE perfect prognosis", "proposed")
    contrast(L, AF, TA, "proposed + archived forecast", "all temperature + archived forecast (no seasonality)")
    # synthetic trajectories
    base_dates = MX["date"]
    for sd in (1.0, 2.0, 3.0):
        aps, nbs, dnbs = [], [], []
        for rep in range(20):
            e = np.zeros((len(base_dates), L)); prev = rng.normal(0, 1, len(base_dates))
            for k in range(1, L+1):
                z = prev if k == 1 else 0.7*prev + np.sqrt(1-0.7**2)*rng.normal(0, 1, len(base_dates))
                prev = z; e[:, k-1] = z*sd*np.sqrt(k/L)
            traj = np.column_stack([obs.reindex(base_dates + pd.Timedelta(days=k)).values for k in range(1, L+1)]) + e
            D = MX.copy()
            D[f"sy_tmax_{L}"] = traj[:, -1]
            cum = np.zeros(len(D))
            for j in (L-2, L-1, L):
                v = traj[:, j-1] if j >= 1 else obs.reindex(base_dates + pd.Timedelta(days=j)).values
                cum += np.clip(v-20, 0, None)
            D[f"sy_cum3_{L}"] = cum
            y, p_, f_, d_ = prospective_oof(D, FEATS + [f"sy_tmax_{L}", f"sy_cum3_{L}"], L, hist=M)
            aps.append(ap(y, p_)); nbs.append(nb(y, p_)); dnbs.append(nb(y, p_) - nb(*sort_by_date(A[2], A[0], A[1])[1:]))
        rows.append(dict(model=f"Synthetic forecast trajectory (target-day sd {sd:.0f} degC), proposed + forecast", lead=L,
                         n=len(y), events=int(y.sum()), AUPRC=round(np.mean(aps), 3), AUPRC_lo=round(np.percentile(aps, 2.5), 3),
                         AUPRC_hi=round(np.percentile(aps, 97.5), 3), NB=round(np.mean(nbs), 4),
                         dNB_vs_proposed=round(np.mean(dnbs), 4), dNB_range_lo=round(np.percentile(dnbs, 2.5), 4),
                         dNB_range_hi=round(np.percentile(dnbs, 97.5), 4), note="20 error draws; interval = range over draws"))
    print("lead", L, "done", flush=True)
out = pd.DataFrame(rows); save(out, "R3_mechanism.csv"); save(pd.DataFrame(drows), "R3_contrasts.csv")
save(pd.concat(oofs, ignore_index=True), "R3_oof_predictions.csv")
print(out[["lead", "model", "AUPRC", "AUPRC_lo", "AUPRC_hi", "NB", "TP", "FP"]].to_string())
print(pd.DataFrame(drows)[["lead", "contrast", "dNB", "blk_lo", "blk_hi"]].to_string())
