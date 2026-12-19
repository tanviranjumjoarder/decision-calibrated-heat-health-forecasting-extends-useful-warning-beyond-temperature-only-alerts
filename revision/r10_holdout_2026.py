"""Revision analysis 10: temporal hold-out, warm season 2026 (29 June - end of the published
record, 27 September 2026). Protocol frozen in HOLDOUT_PROTOCOL.md and committed to the repository
BEFORE the hold-out outcomes were downloaded. The hold-out was not entirely unseen (12 late-season
counts were displayed beforehand), and secondary forecast contrasts were changed after scoring;
see HOLDOUT_CHRONOLOGY.md. Models are fitted from the development snapshot each time this script
runs (information cutoff 29 June 2026); the fit reads no hold-out value.

Frozen design
  * hold-out origins t >= H0 = 2026-06-29 (the day after the last ED date in the analysis
    snapshot), t and t+L both in June-September, t+L <= last published ED date
  * every model is fitted ONCE, on the analysis snapshot only, with the information available
    at H0: training outcomes dated <= H0 - DELAY (22 June 2026); red-day threshold = 90th
    percentile of warm-season ED excess dated <= 22 June 2026; no refitting during the hold-out
  * calibration, features, hyperparameter grids and p_t = 0.10 exactly as in R1
  * primary contrasts (lead 7 days): proposed minus lagged-Tmax alert; proposed minus
    seasonality-only; proposed minus alert-every-day. Leads 1 and 3 days and all other
    comparators are secondary/descriptive
  * uncertainty: 14-day moving blocks inside the single hold-out season, 2,000 replicates
  * reading rule: an advantage is 'supported' if the 95% block interval of the net-benefit
    difference excludes zero and is positive, 'contradicted' if it excludes zero and is
    negative, otherwise 'inconclusive'; a lead with fewer than 5 hold-out events is
    'uninformative'

Run: python revision/r10_holdout_2026.py   (downloads and caches the hold-out data)
"""
import os, io, json, hashlib, datetime as dt
import numpy as np, pandas as pd, requests
from common import *
from common import CTX
from models import Tuned, TUNE_LOG, C_GRID, GBM_GRID, GAM_COLS, add_crossbasis, gam_est, gbm_est
from forecasts import forecast_features

H0 = pd.Timestamp("2026-06-29")
AVAIL = H0 - pd.Timedelta(days=DELAY)
HD = os.path.join(ROOT, "data", "holdout_2026"); os.makedirs(HD, exist_ok=True)
UK = ("https://api.ukhsa-dashboard.data.gov.uk/themes/climate_and_environment/sub_themes/seasonal_environmental"
      "/topics/heat-or-sunstroke/geography_types/Nation/geographies/England/metrics/{}")
HADCET = "https://www.metoffice.gov.uk/hadobs/hadcet/data/{}"


def _meta(path, url):
    with open(path + ".meta.json", "w") as f:
        json.dump(dict(url=url, retrieved_utc=dt.datetime.utcnow().isoformat(timespec="seconds"),
                       sha256=hashlib.sha256(open(path, "rb").read()).hexdigest()), f, indent=1)


def get_ukhsa(metric, col):
    path = os.path.join(HD, f"{col}.csv")
    if os.path.exists(path): return pd.read_csv(path, parse_dates=["date"])
    url, params, out = UK.format(metric), {"page_size": 365, "year": 2026}, []
    while url:
        j = requests.get(url, params=params, timeout=60).json(); out += j["results"]; url = j.get("next"); params = None
    df = pd.DataFrame(out)[["date", "metric_value", "in_reporting_delay_period"]]
    df.columns = ["date", col, f"{col}_in_delay"]; df["date"] = pd.to_datetime(df["date"])
    df.to_csv(path, index=False); _meta(path, UK.format(metric)); return df


def get_hadcet(kind):
    path = os.path.join(HD, f"hadcet_{kind}.csv")
    if os.path.exists(path): return pd.read_csv(path, parse_dates=["date"])
    fname = {"mean": "meantemp_daily_totals.txt", "max": "maxtemp_daily_totals.txt"}[kind]
    txt = requests.get(HADCET.format(fname), timeout=60).text
    rows = [ln.split()[:2] for ln in txt.splitlines() if ln.strip() and not ln.lower().startswith("date")]
    df = pd.DataFrame(rows, columns=["date", f"cet_{kind}"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce"); df[f"cet_{kind}"] = pd.to_numeric(df[f"cet_{kind}"], errors="coerce")
    df = df.dropna().query("date >= '2026-01-01'"); df.to_csv(path, index=False); _meta(path, HADCET.format(fname)); return df


# ---------------------------------------------------------------- data
cnt = get_ukhsa("heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay", "ed_heat_count")
bas = get_ukhsa("heat-or-sunstroke_syndromic_emergencyDepartment_baselineCountsByDay", "ed_heat_baseline")
hx, hm = get_hadcet("max"), get_hadcet("mean")
new = cnt.merge(bas, on="date", how="outer").merge(hx, on="date", how="outer").merge(hm, on="date", how="outer")
new = new[new.date >= H0]
snap = panel[["date", "cet_mean", "cet_max", "ed_heat_count", "ed_heat_baseline"]]
snap = snap[snap.date < H0]
# temperatures: snapshot values where present, newly downloaded HadCET after the snapshot ends
tnew = pd.concat([hx, hm.drop(columns="date")], axis=1)
ext = pd.concat([snap, new[["date", "ed_heat_count", "ed_heat_baseline"]]], ignore_index=True)
ext = ext.merge(hx.rename(columns={"cet_max": "cx"}), on="date", how="left").merge(hm.rename(columns={"cet_mean": "cm"}), on="date", how="left")
ext["cet_max"] = ext["cet_max"].fillna(ext["cx"]); ext["cet_mean"] = ext["cet_mean"].fillna(ext["cm"])
ext = ext.drop(columns=["cx", "cm"]).sort_values("date").reset_index(drop=True)
full = pd.date_range(ext.date.min(), ext.date.max(), freq="D")
ext = ext.set_index("date").reindex(full).rename_axis("date").reset_index()
PX = add_features(ext)
PX2, CB = add_crossbasis(PX)
FC = forecast_features(PX)
PX = PX.merge(PX2[["date"] + CB], on="date").merge(FC, on="date", how="left")
WX = PX[PX.date.dt.month.isin(WARM)].dropna(subset=["ed_excess"]).reset_index(drop=True)
last_ed = new.dropna(subset=["ed_heat_count", "ed_heat_baseline"]).date.max()
print("hold-out ED published through", last_ed.date(), "| training outcomes through", AVAIL.date())

TRAIN = WX[WX.date < H0]; TEST = WX[WX.date >= H0]
thr = float(TRAIN.loc[TRAIN.date <= AVAIL, "ed_excess"].quantile(0.90))


def fc_cols(L): return [f"fc_tmax_{L}", f"fc_cum3_{L}"]


def specs(L):
    return {
        "Proposed (full, C=0.5)": (FEATS, lambda: base_logistic(0.5)),
        "Temp-only: lagged Tmax": (TMAX_LAGS, lambda: base_logistic(0.5)),
        "Temp-only: Tmax + cumulative heat": (CUMHEAT, lambda: base_logistic(0.5)),
        "Temp-only: all temperature features": (TEMP_STRONG, lambda: base_logistic(0.5)),
        "Seasonality only (sin/cos day-of-year)": (SEASON, lambda: base_logistic(0.5)),
        "GAM-style spline logistic": (GAM_COLS + SEASON, lambda: Tuned(gam_est(), C_GRID, "gam_C")),
        "DLNM-style lagged-temperature logistic": (CB, lambda: Tuned(base_logistic(), C_GRID, "dlnm_C")),
        "Gradient boosting, tuned": (FEATS, lambda: Tuned(gbm_est(), GBM_GRID, "gbm")),
        "Proposed + archived forecast": (FEATS + fc_cols(L), lambda: base_logistic(0.5)),
        "Temp-only + archived forecast": (TMAX_LAGS + fc_cols(L), lambda: base_logistic(0.5)),
        "All temperature + archived forecast": (TEMP_STRONG + fc_cols(L), lambda: base_logistic(0.5)),  # post hoc, added after review
        "Seasonality + archived forecast": (SEASON + fc_cols(L), lambda: base_logistic(0.5)),
        "GAM-style + archived forecast": (GAM_COLS + SEASON + fc_cols(L), lambda: Tuned(gam_est(extra=fc_cols(L)), C_GRID, "gam_C_fc")),
        "DLNM-style + archived forecast": (CB + fc_cols(L), lambda: Tuned(base_logistic(), C_GRID, "dlnm_C_fc")),
    }


perf, dn, preds, info = [], [], {}, []
for L in LEADS:
    tr = make_sup(TRAIN, list(dict.fromkeys(FEATS + CB + GAM_COLS + fc_cols(L))), L)
    tr = tr[tr.y_date <= AVAIL]
    te = make_sup(WX, list(dict.fromkeys(FEATS + CB + GAM_COLS + fc_cols(L) + ["cet_max", "heatwave_flag"])), L)
    te = te[(te.date >= H0) & (te.y_date <= last_ed)]
    ya = (tr.y_val >= thr).astype(int).values; yb = (te.y_val >= thr).astype(int).values
    info.append(dict(lead=L, threshold=round(thr, 3), n_train=len(tr), train_events=int(ya.sum()), last_train_outcome=tr.y_date.max().date(),
                     n_holdout=len(te), holdout_events=int(yb.sum()), first_origin=te.date.min().date(), last_target=te.y_date.max().date()))
    for name, (feats, fac) in specs(L).items():
        Xa, Xb = tr[feats].copy(), te[feats].copy()
        Xa.index = pd.DatetimeIndex(tr.date.values); Xb.index = pd.DatetimeIndex(te.date.values)
        CTX.update(lead=L, fold="holdout", delay=DELAY, step_days=1, tag=name)
        pb, used = platt_cv3(fac, Xa, ya, Xb); CTX.clear()
        d_ = te.date.values; preds[(name, L)] = (yb, pb, d_)
        s = summarise(yb, pb, d_); s.update(model=name, lead=L); perf.append(s)
    al = {"Rule: Tmax(t) >= 25 C": te.cet_max.values >= 25, "Rule: Tmax(t) >= 27 C": te.cet_max.values >= 27,
          "Rule: heatwave flag (3 d >= 25 C)": te.heatwave_flag.values == 1,
          "Alert every day": np.ones(len(te), bool), "Never alert": np.zeros(len(te), bool)}
    yA, pA, dA = preds[("Proposed (full, C=0.5)", L)]
    for rname, a_ in al.items():
        perf.append(dict(model=rname, lead=L, n=len(yb), events=int(yb.sum()), NB=round(nb_rule(yb, a_), 4),
                         alerts=int(a_.sum()), TP=int((a_ & (yb == 1)).sum()), FP=int((a_ & (yb == 0)).sum())))
        r = paired_rule(yA, pA, dA, a_); r.update(lead=L, comparator=rname); dn.append(r)
    for name in specs(L):
        if name.startswith("Proposed (full"): continue
        r = paired_dnb(yA, pA, dA, *preds[(name, L)]); r.update(lead=L, comparator=name); dn.append(r)
    for a_name, b_name in (("Proposed + archived forecast", "Temp-only + archived forecast"),
                           ("Proposed + archived forecast", "All temperature + archived forecast"),
                           ("Proposed + archived forecast", "Seasonality + archived forecast"),
                           ("Proposed + archived forecast", "GAM-style + archived forecast"),
                           ("Proposed + archived forecast", "DLNM-style + archived forecast"),
                           ("Seasonality only (sin/cos day-of-year)", "Temp-only: lagged Tmax")):
        r = paired_dnb(*preds[(a_name, L)], *preds[(b_name, L)]); r.update(lead=L, comparator=f"[{a_name}] minus [{b_name}]"); dn.append(r)

info = pd.DataFrame(info); perf = pd.DataFrame(perf); dn = pd.DataFrame(dn)


def verdict(r):
    ev = int(info.set_index("lead").loc[r["lead"], "holdout_events"])
    if ev < 5: return "uninformative (<5 events)"
    return "supported" if r["blk_lo"] > 0 else ("contradicted" if r["blk_hi"] < 0 else "inconclusive")


dn["reading"] = dn.apply(verdict, axis=1)
dn["primary"] = (dn.lead == 7) & dn.comparator.isin(["Temp-only: lagged Tmax", "Seasonality only (sin/cos day-of-year)", "Alert every day"])
save(info, "R10_holdout_design.csv"); save(perf, "R10_holdout_performance.csv"); save(dn, "R10_holdout_netbenefit.csv")

# Sensitivity: drop forecast targets dated 16-27 September 2026, whose ED counts were displayed once
# by an API request made before the protocol was frozen (revision/HOLDOUT_PROTOCOL.md).
SEEN = (pd.Timestamp("2026-09-16"), pd.Timestamp("2026-09-27"))
ex = []
for L in LEADS:
    def keep(t):
        d_ = pd.to_datetime(t[2]) + pd.Timedelta(days=L); m = ~((d_ >= SEEN[0]) & (d_ <= SEEN[1]))
        return tuple(np.asarray(x)[m] for x in t)
    yA, pA, dA = keep(preds[("Proposed (full, C=0.5)", L)])
    for name in ("Temp-only: lagged Tmax", "Seasonality only (sin/cos day-of-year)"):
        r = paired_dnb(yA, pA, dA, *keep(preds[(name, L)])); r.update(lead=L, comparator=name); ex.append(r)
    r = paired_rule(yA, pA, dA, np.ones(len(yA), bool)); r.update(lead=L, comparator="Alert every day"); ex.append(r)
    r = paired_dnb(*keep(preds[("Proposed + archived forecast", L)]), *keep(preds[("Temp-only + archived forecast", L)]))
    r.update(lead=L, comparator="[Proposed + archived forecast] minus [Temp-only + archived forecast]"); ex.append(r)
    for r in ex[-4:]: r.update(n=len(yA), events=int(yA.sum()))
ex = pd.DataFrame(ex); ex["excluded_targets"] = "2026-09-16 to 2026-09-27"
ex["reading"] = ex.apply(lambda r: "uninformative (<5 events)" if r["events"] < 5 else
                         ("supported" if r["blk_lo"] > 0 else ("contradicted" if r["blk_hi"] < 0 else "inconclusive")), axis=1)
save(ex, "R10_holdout_excl_seen_sensitivity.csv"); print(ex.to_string(index=False))
rows = []
for (name, L), (y, p_, d_) in preds.items():
    rows += [dict(model=name, lead=L, date=str(pd.Timestamp(x).date()), y=int(a), p=float(b)) for a, b, x in zip(y, p_, d_)]
save(pd.DataFrame(rows), "R10_holdout_predictions.csv")
print(info.to_string(index=False))
print(perf[["lead", "model", "events", "AUPRC", "NB", "NB_blk_lo", "NB_blk_hi", "TP", "FP", "cal_slope"]].to_string(index=False))
print(dn[["lead", "comparator", "dNB", "blk_lo", "blk_hi", "reading", "primary"]].to_string(index=False))
