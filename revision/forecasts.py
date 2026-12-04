"""Archived numerical weather forecasts for the forecast-driven analyses (R3, R10).

Source: Open-Meteo Previous Runs API (keyless), grid point 52.5 N, 1.9 W (central England, the
point used for the ERA5 humidity series). For every valid hour the API returns the value of the
model run issued k x 24 h earlier ("temperature_2m_previous_dayk", k = 1..7). The daily maximum
of temperature_2m_previous_dayk over the hours of day d is the k-day-ahead forecast of day d's
maximum temperature, from runs that were available on the morning after origin d - k.

Mapping to HadCET. A fixed linear map CET_max = a + b * grid_max is fitted once on 1 January -
6 July 2024, before the first ED observation, using the grid point's analysis (temperature_2m)
and observed HadCET. The k-day forecast of CET_max for day t+k issued at origin t is then
a + b * forecast_k(t+k). No later information is used.

Forecast features for origin t and lead L (all known on the morning of t+1):
  fc_tmax_L : forecast CET_max for the target day t+L
  fc_cum3_L : heat-degree sum (CET_max - 20)+ over days t+L-2 .. t+L, using forecasts for days
              after t (each from the same issue time) and observations for days <= t
  fc_hmax_L : maximum forecast CET_max over days t+1 .. t+L
"""
import os, json, hashlib, datetime as dt
import numpy as np, pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data", "openmeteo_previous_runs_tmax.csv")
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def fetch(start="2024-01-01", end="2026-09-30"):
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, parse_dates=["date"])
    hv = ["temperature_2m"] + [f"temperature_2m_previous_day{k}" for k in range(1, 8)]
    r = requests.get(URL, timeout=120, params=dict(latitude=52.5, longitude=-1.9, hourly=",".join(hv),
                                                   start_date=start, end_date=end, timezone="Europe/London"))
    r.raise_for_status(); j = r.json()
    h = pd.DataFrame(j["hourly"]); h["date"] = pd.to_datetime(h["time"]).dt.normalize()
    d = h.groupby("date")[hv].max().reset_index()
    d = d.rename(columns={"temperature_2m": "grid_an"} | {f"temperature_2m_previous_day{k}": f"grid_fc{k}" for k in range(1, 8)})
    d.to_csv(CACHE, index=False)
    with open(CACHE + ".meta.json", "w") as f:
        json.dump(dict(url=r.url, retrieved_utc=dt.datetime.utcnow().isoformat(timespec="seconds"),
                       sha256=hashlib.sha256(open(CACHE, "rb").read()).hexdigest()), f, indent=1)
    return d


def cet_map(P, fc):
    """Fixed linear map from grid-point daily max to HadCET max, fitted before the study period."""
    m = fc.merge(P[["date", "cet_max"]], on="date").dropna(subset=["grid_an", "cet_max"])
    m = m[(m.date >= "2024-01-01") & (m.date <= "2024-07-06")]
    b, a = np.polyfit(m["grid_an"], m["cet_max"], 1)
    return float(a), float(b), len(m)


def forecast_features(P, leads=(1, 3, 7)):
    """Return a frame indexed by origin date with fc_tmax_L, fc_cum3_L, fc_hmax_L for each lead."""
    fc = fetch(); a, b, n = cet_map(P, fc)
    G = fc.set_index("date"); obs = P.set_index("date")["cet_max"]
    origins = P["date"]
    out = pd.DataFrame({"date": origins})
    for L in leads:
        tmax_paths = []
        for k in range(1, L+1):  # forecast for day t+k issued at origin t
            v = G[f"grid_fc{k}"].reindex(origins + pd.Timedelta(days=k)).values
            tmax_paths.append(a + b*v)
        tmax_paths = np.column_stack(tmax_paths)  # n x L
        out[f"fc_tmax_{L}"] = tmax_paths[:, -1]
        out[f"fc_hmax_{L}"] = np.nanmax(tmax_paths, axis=1) if L > 1 else tmax_paths[:, -1]
        cum = np.zeros(len(origins))
        for j in (L-2, L-1, L):  # days t+L-2 .. t+L
            if j >= 1:
                v = tmax_paths[:, j-1]
            else:
                v = obs.reindex(origins + pd.Timedelta(days=j)).values
            cum = cum + np.clip(v - 20, 0, None)
        out[f"fc_cum3_{L}"] = cum
    out.attrs["map"] = dict(a=a, b=b, n=n)
    return out


def forecast_skill(P, F, leads=(1, 3, 7), months=(6, 7, 8, 9)):
    """MAE of the mapped forecast of CET_max against observed HadCET, warm season."""
    obs = P.set_index("date")["cet_max"]; rows = []
    for L in leads:
        o = obs.reindex(F["date"] + pd.Timedelta(days=L)).values
        e = F[f"fc_tmax_{L}"].values - o
        w = F["date"].dt.month.isin(months).values & np.isfinite(e)
        pers = obs.reindex(F["date"]).values - o
        rows.append(dict(lead=L, n=int(w.sum()), MAE=round(float(np.nanmean(np.abs(e[w]))), 2),
                         bias=round(float(np.nanmean(e[w])), 2),
                         MAE_persistence=round(float(np.nanmean(np.abs(pers[w]))), 2)))
    return pd.DataFrame(rows)
