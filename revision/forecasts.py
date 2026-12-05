"""Archived numerical weather forecasts for the forecast-driven analyses (R3, R10).

Source: Open-Meteo Previous Runs API (keyless), model ECMWF IFS 0.25 deg ("ecmwf_ifs025"), grid point
52.5 N, 1.9 W (central England, the point used for the ERA5 humidity series). The API aligns past runs
to fixed lead-time offsets: for a valid hour h, "temperature_2m_previous_dayk" is the value predicted
k x 24 h before h, i.e. from a run initialised no later than h - 24k h. Historical single runs (fixed
initialisation, all forecast hours) of this 0.25 deg product are held by the archive consulted (Open-Meteo Single Runs API) only from
April 2026 (the 9 km IFS HRES product from 14 March 2024; ECMWF open data keep the last 12 runs), so for 2024-2025 the
forecasts are a fixed-lead retrospective approximation rather than the output of one run.

Issue-time rule. A forecast is issued at the end of day t (24:00 local). For a target day t+k only valid
hours 00:00-17:00 local are used (the daily maximum in central England occurs before 17:00 on almost all
warm-season days). Every value used was therefore predicted from a run initialised no later than 17:00
local on day t, i.e. the ECMWF 12 UTC run or earlier (06/18 UTC runs do not reach 7 days); ECMWF open
data for the 12 UTC run are published by about 20 UTC, before the issue time. The hourly values, valid
times and the model identifier are archived in data/openmeteo_previous_runs_ecmwf_ifs025_hourly.csv.

Mapping to HadCET. A fixed linear map CET_max = a + b * grid_max is fitted once on 3 February -
6 July 2024 (the start of the ECMWF archive to the last day before the first ED observation), using
the grid point's shortest-lead values (temperature_2m) over the same hours and observed HadCET.

Forecast features for origin t and lead L:
  fc_tmax_L : forecast CET_max for the target day t+L
  fc_cum3_L : heat-degree sum (CET_max - 20)+ over days t+L-2 .. t+L, using forecasts for days
              after t and observations for days <= t
  fc_hmax_L : maximum forecast CET_max over days t+1 .. t+L
"""
import os, json, hashlib, datetime as dt
import numpy as np, pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MODEL = "ecmwf_ifs025"
CACHE = os.path.join(ROOT, "data", f"openmeteo_previous_runs_{MODEL}_hourly.csv")
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAST_HOUR = 17          # last local valid hour used for the daily maximum
MAP_START, MAP_END = "2024-02-03", "2024-07-06"


def fetch(start="2024-01-01", end="2026-09-30"):
    """Hourly archived forecasts (valid time in Europe/London), cached with provenance."""
    if not os.path.exists(CACHE):
        hv = ["temperature_2m"] + [f"temperature_2m_previous_day{k}" for k in range(1, 8)]
        r = requests.get(URL, timeout=300, params=dict(latitude=52.5, longitude=-1.9, hourly=",".join(hv),
                         models=MODEL, start_date=start, end_date=end, timezone="Europe/London"))
        r.raise_for_status(); j = r.json()
        h = pd.DataFrame(j["hourly"]).rename(columns={"time": "valid_time_local"})
        h.insert(1, "model", MODEL)
        h.to_csv(CACHE, index=False)
        with open(CACHE + ".meta.json", "w") as f:
            json.dump(dict(url=r.url, model=MODEL, timezone="Europe/London",
                           retrieved_utc=dt.datetime.utcnow().isoformat(timespec="seconds"),
                           sha256=hashlib.sha256(open(CACHE, "rb").read()).hexdigest()), f, indent=1)
    return pd.read_csv(CACHE)


def daily(h=None):
    """Daily maximum over valid hours 00:00-LAST_HOUR local; NaN if fewer than 10 of hours 08-17 exist."""
    h = fetch() if h is None else h
    t = pd.to_datetime(h["valid_time_local"]); h = h.assign(date=t.dt.normalize(), hour=t.dt.hour)
    h = h[h.hour <= LAST_HOUR]
    cols = ["temperature_2m"] + [f"temperature_2m_previous_day{k}" for k in range(1, 8)]
    mx = h.groupby("date")[cols].max()
    core = h[h.hour >= 8].groupby("date")[cols].count()
    mx = mx.where(core >= 10)
    mx = mx.rename(columns={"temperature_2m": "grid_an"} | {f"temperature_2m_previous_day{k}": f"grid_fc{k}" for k in range(1, 8)})
    return mx.reset_index()


def cet_map(P, fc):
    """Fixed linear map from grid-point daily max to HadCET max, fitted before the study period."""
    m = fc.merge(P[["date", "cet_max"]], on="date").dropna(subset=["grid_an", "cet_max"])
    m = m[(m.date >= MAP_START) & (m.date <= MAP_END)]
    b, a = np.polyfit(m["grid_an"], m["cet_max"], 1)
    return float(a), float(b), len(m)


def forecast_features(P, leads=(1, 3, 7)):
    """Return a frame indexed by origin date with fc_tmax_L, fc_cum3_L, fc_hmax_L for each lead."""
    fc = daily(); a, b, n = cet_map(P, fc)
    G = fc.set_index("date"); obs = P.set_index("date")["cet_max"]
    origins = P["date"]
    out = pd.DataFrame({"date": origins})
    for L in leads:
        tmax_paths = []
        for k in range(1, L+1):  # forecast for day t+k, predicted >= 24k h before each valid hour
            v = G[f"grid_fc{k}"].reindex(origins + pd.Timedelta(days=k)).values
            tmax_paths.append(a + b*v)
        tmax_paths = np.column_stack(tmax_paths)  # n x L
        out[f"fc_tmax_{L}"] = tmax_paths[:, -1]
        with np.errstate(all="ignore"):
            out[f"fc_hmax_{L}"] = np.nanmax(tmax_paths, axis=1) if L > 1 else tmax_paths[:, -1]
        cum = np.zeros(len(origins))
        for j in (L-2, L-1, L):  # days t+L-2 .. t+L
            v = tmax_paths[:, j-1] if j >= 1 else obs.reindex(origins + pd.Timedelta(days=j)).values
            cum = cum + np.clip(v - 20, 0, None)
        out[f"fc_cum3_{L}"] = cum
    out.attrs["map"] = dict(a=a, b=b, n=n)
    return out


def forecast_skill(P, F, leads=(1, 3, 7), months=(6, 7, 8, 9), origins=None):
    """MAE of the mapped forecast of CET_max against observed HadCET, warm season.

    With origins (the modelling origins), the errors are computed on exactly those forecast origins and their
    targets, i.e. the same dates as the Chronos-Bolt zero-shot forecasts of r4_tsfm.py, so that the two forecast
    sources and persistence are compared on one joined set of dates. Without origins, every warm-season origin in
    the archive is used (a wider, descriptive sample)."""
    obs = P.set_index("date")["cet_max"]; rows = []
    for L in leads:
        o = obs.reindex(F["date"] + pd.Timedelta(days=L)).values
        e = F[f"fc_tmax_{L}"].values - o
        w = F["date"].dt.month.isin(months).values & np.isfinite(e)
        if origins is not None:
            w &= F["date"].isin(pd.to_datetime(origins)).values
        pers = obs.reindex(F["date"]).values - o
        rows.append(dict(lead=L, sample="modelling origins" if origins is not None else "all warm-season origins",
                         n=int(w.sum()), MAE=round(float(np.nanmean(np.abs(e[w]))), 2),
                         bias=round(float(np.nanmean(e[w])), 2),
                         MAE_persistence=round(float(np.nanmean(np.abs(pers[w]))), 2)))
    return pd.DataFrame(rows)
