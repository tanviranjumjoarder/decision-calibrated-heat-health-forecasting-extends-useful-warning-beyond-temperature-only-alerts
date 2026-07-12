"""Phase 11 - Multi-country external validation of the heat->mortality claims.

Genuinely extends the single-second-country (Spain) concordance check to many
European countries, using the SAME method as the paper's Spain analysis:
  * Eurostat weekly all-cause mortality (demo_r_mwk_ts, sex=Total), open data.
  * Serfling-style harmonic + linear-trend expected baseline, fitted with the
    2020-2022 pandemic years EXCLUDED (matching Section 3.9).
  * Weekly excess = observed - expected.
  * Weekly heat = mean daily maximum temperature for a major city, from the
    keyless Open-Meteo ERA5 archive.
  * Summer weeks only (ISO weeks 22-39, ~ June-September).
Per country we test the two transferable health-side claims from Table 9:
  (1) health extremes heavy-tailed  -> GPD shape xi > 0 (peaks over P90 excess)
  (2) heat drives health            -> Pearson r(heat, excess) > 0, p < 0.05
Every number printed here is computed from live open data. Nothing is invented.
"""
import urllib.request, ssl, json, math, time
import numpy as np
import pandas as pd
from scipy import stats
from datetime import date

ctx = ssl.create_default_context()
def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "f4-research"})
            with urllib.request.urlopen(req, timeout=45, context=ctx) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if k == tries-1: raise
            time.sleep(2)

# ---- representative city per country (capital / largest), lat, lon ----
COUNTRIES = {
    "ES": ("Spain",       40.42, -3.70),   # Madrid  (paper's second country; re-checked here)
    "IT": ("Italy",       41.90, 12.50),   # Rome
    "FR": ("France",      48.85,  2.35),   # Paris
    "PT": ("Portugal",    38.72, -9.14),   # Lisbon
    "EL": ("Greece",      37.98, 23.73),   # Athens
    "DE": ("Germany",     52.52, 13.40),   # Berlin
    "NL": ("Netherlands", 52.37,  4.90),   # Amsterdam
    "BE": ("Belgium",     50.85,  4.35),   # Brussels
    "AT": ("Austria",     48.21, 16.37),   # Vienna
    "PL": ("Poland",      52.23, 21.01),   # Warsaw
    "CZ": ("Czechia",     50.08, 14.44),   # Prague
    "SE": ("Sweden",      59.33, 18.07),   # Stockholm
    "FI": ("Finland",     60.17, 24.94),   # Helsinki
    "NO": ("Norway",      59.91, 10.75),   # Oslo
}
Y0, Y1 = 2015, 2024                 # 10-year window
PANDEMIC = {2020, 2021, 2022}       # excluded from baseline fit, matching paper
SUMMER = set(range(22, 40))         # ISO weeks ~ June-September

# ---------- 1. Eurostat weekly deaths (one call, all geos) ----------
print("Fetching Eurostat weekly mortality ...")
EU = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
      "demo_r_mwk_ts?format=JSON&lang=EN&sex=T")
j = json.loads(get(EU))
geo_idx = j["dimension"]["geo"]["category"]["index"]
time_idx = j["dimension"]["time"]["category"]["index"]
sizes = j["size"]; ids = j["id"]
# flat index = ((freq*sex + sex_i)*unit ... ) standard JSON-stat row-major over ids order
# ids = ['freq','sex','unit','geo','time']; only geo & time vary
n_geo, n_time = sizes[ids.index("geo")], sizes[ids.index("time")]
val = j["value"]
time_keys = list(time_idx.keys())   # e.g. '2015-W01'
def series_for(geo):
    gi = geo_idx.get(geo)
    if gi is None: return None
    rows = {}
    base = gi * n_time
    for wk, ti in time_idx.items():
        v = val.get(str(base + ti))
        if v is not None:
            rows[wk] = v
    return rows

def iso_year_week(wk):
    y, w = wk.split("-W"); return int(y), int(w)

# ---------- 2. Open-Meteo weekly heat per city ----------
def weekly_heat(lat, lon):
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
           f"&start_date={Y0}-01-01&end_date={Y1}-12-31&daily=temperature_2m_max&timezone=UTC")
    d = json.loads(get(url))["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "tmax": d["temperature_2m_max"]})
    iso = df["date"].dt.isocalendar()
    df["y"] = iso["year"].astype(int); df["w"] = iso["week"].astype(int)
    g = df.groupby(["y", "w"])["tmax"].mean().reset_index()   # mean daily max per ISO week
    return g

def serfling_excess(dfw):
    """dfw: columns y,w,deaths. Fit harmonic+trend on non-pandemic weeks, return excess."""
    d = dfw.copy()
    d["t"] = np.arange(len(d))
    ang = 2*np.pi*d["w"]/52.0
    X = np.column_stack([np.ones(len(d)), d["t"],
                         np.sin(ang), np.cos(ang),
                         np.sin(2*ang), np.cos(2*ang)])
    fit_mask = ~d["y"].isin(PANDEMIC)
    beta, *_ = np.linalg.lstsq(X[fit_mask.values], d.loc[fit_mask, "deaths"].values, rcond=None)
    d["expected"] = X @ beta
    d["excess"] = d["deaths"] - d["expected"]
    return d

def gpd_shape(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    thr = np.quantile(x, 0.90)
    exc = x[x > thr] - thr
    if len(exc) < 8: return np.nan
    c, loc, scale = stats.genpareto.fit(exc, floc=0)
    return c   # xi

results = []
for geo, (name, lat, lon) in COUNTRIES.items():
    try:
        raw = series_for(geo)
        if not raw:
            print(f"  {name:12s}: no Eurostat series"); continue
        recs = []
        for wk, dv in raw.items():
            y, w = iso_year_week(wk)
            if Y0 <= y <= Y1 and 1 <= w <= 53:
                recs.append((y, w, float(dv)))
        dfw = pd.DataFrame(recs, columns=["y","w","deaths"]).sort_values(["y","w"]).reset_index(drop=True)
        if len(dfw) < 200:
            print(f"  {name:12s}: sparse ({len(dfw)} wks)"); continue
        d = serfling_excess(dfw)
        heat = weekly_heat(lat, lon)
        m = d.merge(heat, on=["y","w"], how="inner")
        s = m[m["w"].isin(SUMMER)].dropna(subset=["excess","tmax"])
        if len(s) < 40:
            print(f"  {name:12s}: few summer wks ({len(s)})"); continue
        r, p = stats.pearsonr(s["tmax"], s["excess"])
        xi = gpd_shape(s["excess"])
        # hottest-decile summer weeks vs rest
        hot = s[s["tmax"] >= s["tmax"].quantile(0.90)]
        cool = s[s["tmax"] < s["tmax"].quantile(0.90)]
        results.append(dict(country=name, geo=geo, n_summer=len(s),
                            r=round(r,3), p=p, gpd_xi=round(xi,3) if xi==xi else np.nan,
                            hot_excess=round(hot["excess"].mean(),0),
                            cool_excess=round(cool["excess"].mean(),0)))
        print(f"  {name:12s}: n={len(s):3d}  r={r:+.3f} (p={p:.1e})  GPD xi={xi:+.2f}  "
              f"hot={hot['excess'].mean():.0f} vs cool={cool['excess'].mean():.0f}")
        time.sleep(1)
    except Exception as e:
        print(f"  {name:12s}: ERROR {type(e).__name__}: {str(e)[:70]}")

R = pd.DataFrame(results)
R.to_csv("results/phase11_multicountry.csv", index=False)
print("\n==== SUMMARY (real, computed) ====")
n = len(R)
heat_drives = R[(R["r"] > 0) & (R["p"] < 0.05)]
heavy_tail = R[R["gpd_xi"] > 0]
print(f"countries analysed: {n}")
print(f"heat drives summer mortality (r>0, p<0.05): {len(heat_drives)}/{n}  -> {sorted(heat_drives['country'])}")
print(f"health extremes heavy-tailed (GPD xi>0):    {len(heavy_tail)}/{n}  -> {sorted(heavy_tail['country'])}")
print(f"median r = {R['r'].median():+.3f}; median GPD xi = {R['gpd_xi'].median():+.2f}")
print("\nwrote results/phase11_multicountry.csv")
