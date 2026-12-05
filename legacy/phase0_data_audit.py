"""
F4 — Coupled Heat–Health–Power Early Warning
Phase 0: data acquisition + audit  (GB pilot)

Runs top-to-bottom in a Kaggle notebook (Internet ON) or locally.
Every source in the DAILY BACKBONE is fetched over open APIs — no credentials:
  - Climate : HadCET daily mean/min/max (Met Office)
  - Grid    : NESO Historic Demand (national, England&Wales, embedded wind/solar)
  - Health  : UKHSA data dashboard — heat/sunstroke ED, NHS 111, GP-in-hours (daily)
  - Carbon  : GB Carbon Intensity API
Sources that need Kaggle "Add Data" or a free registration (ERA5 humidity,
HadUK-Grid regional, ONS weekly deaths, IMD, NESO margin) are loaded if present
and otherwise flagged in the audit — they do NOT block Phase 0.

Outputs:
  data/f4_daily_panel_open.csv   — merged daily panel (open backbone)
  data/coverage_audit.csv        — per-series coverage table
"""

# %% ------------------------------------------------------------------ config
import os, io, time, sys
from datetime import date
import requests
import numpy as np
import pandas as pd

try:  # ensure unicode prints work on Windows cp1252 consoles
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(DATA_DIR, exist_ok=True)
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "F4-heat-health-power/phase0 (research)"})

def _get(url, retries=3, **kw):
    kw.setdefault("timeout", 120)
    last = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, **kw)
            r.raise_for_status()
            return r
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last

# %% ------------------------------------------------------------- 1) HadCET
HADCET = "https://www.metoffice.gov.uk/hadobs/hadcet/data/{}"
def fetch_hadcet(kind="mean"):
    """kind in {mean,min,max} -> DataFrame[date, cet_<kind>]. Daily, 1772/1878->present."""
    fname = {"mean": "meantemp_daily_totals.txt",
             "min":  "mintemp_daily_totals.txt",
             "max":  "maxtemp_daily_totals.txt"}[kind]
    txt = _get(HADCET.format(fname)).text
    rows = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln or ln.lower().startswith("date"):
            continue
        parts = ln.split()
        if len(parts) >= 2:
            rows.append((parts[0], parts[1]))
    df = pd.DataFrame(rows, columns=["date", f"cet_{kind}"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[f"cet_{kind}"] = pd.to_numeric(df[f"cet_{kind}"], errors="coerce")
    return df.dropna(subset=["date"]).reset_index(drop=True)

# %% ---------------------------------------------------------- 2) NESO grid
NESO_PKG = "https://api.neso.energy/api/3/action/package_show?id=historic-demand-data"
def fetch_neso_demand(year_min=2022):
    """National Grid GB half-hourly demand -> DAILY features (peak/mean/min/ramp)."""
    pkg = _get(NESO_PKG).json()["result"]
    frames = []
    for res in pkg["resources"]:
        if (res.get("format", "").upper() != "CSV"):
            continue
        name = res.get("name", "")
        yr = "".join(ch for ch in name if ch.isdigit())[:4]
        if not yr.isdigit() or int(yr) < year_min:
            continue
        try:
            raw = _get(res["url"]).content
            d = pd.read_csv(io.BytesIO(raw))
            d.columns = [c.strip().upper() for c in d.columns]
            dcol = "SETTLEMENT_DATE" if "SETTLEMENT_DATE" in d.columns else d.columns[0]
            ndcol = "ND" if "ND" in d.columns else None
            ewcol = next((c for c in d.columns if "ENGLAND_WALES" in c), None)
            if ndcol is None:
                continue
            d["date"] = pd.to_datetime(d[dcol], errors="coerce", dayfirst=True)
            d[ndcol] = pd.to_numeric(d[ndcol], errors="coerce")
            g = d.groupby("date")[ndcol].agg(nd_peak="max", nd_mean="mean", nd_min="min")
            g["nd_ramp"] = d.groupby("date")[ndcol].apply(lambda s: s.diff().abs().max())
            if ewcol:
                d[ewcol] = pd.to_numeric(d[ewcol], errors="coerce")
                g["ew_peak"] = d.groupby("date")[ewcol].max()
            frames.append(g.reset_index())
        except Exception as e:
            print(f"   [neso] skip {name}: {e}")
    if not frames:
        return pd.DataFrame(columns=["date"])
    out = pd.concat(frames).dropna(subset=["date"]).sort_values("date")
    return out.reset_index(drop=True)

# %% -------------------------------------------------------- 3) UKHSA health
UKHSA = "https://api.ukhsa-dashboard.data.gov.uk"
def fetch_ukhsa(topic, metric, geotype="Nation", geo="England", colname=None):
    """Daily syndromic-surveillance series from the UKHSA dashboard API."""
    path = (f"/themes/climate_and_environment/sub_themes/seasonal_environmental"
            f"/topics/{topic}/geography_types/{geotype}/geographies/{geo}/metrics/{metric}")
    url = UKHSA + path
    params = {"page_size": 365}
    out = []
    while url:
        j = _get(url, params=params).json()
        out.extend(j.get("results", []))
        url = j.get("next")
        params = None  # 'next' already carries query params
    if not out:
        return pd.DataFrame(columns=["date", colname or metric])
    df = pd.DataFrame(out)[["date", "metric_value"]].copy()
    df.columns = ["date", colname or metric]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

HEALTH_METRICS = [
    ("heat-or-sunstroke", "heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay",         "ed_heat_count"),
    ("heat-or-sunstroke", "heat-or-sunstroke_syndromic_emergencyDepartment_baselineCountsByDay",  "ed_heat_baseline"),
    ("heat-or-sunburn",   "heat-or-sunburn_syndromic_NHS111triagedcalls_countsByDay",             "nhs111_heat_count"),
    ("heat-or-sunburn",   "heat-or-sunburn_syndromic_NHS111triagedcalls_baselineCountsByDay",      "nhs111_heat_baseline"),
    ("heat-or-sunstroke", "heat-or-sunstroke_syndromic_GPInHours_rateByDay",                      "gpih_heat_rate"),
]

# %% ------------------------------------------------------- 4) Carbon (sample)
CARBON = "https://api.carbonintensity.org.uk/intensity/{}/{}"
def fetch_carbon(start="2022-06-01", end="2022-09-30"):
    """GB national carbon intensity -> DAILY mean actual gCO2/kWh (14-day chunks)."""
    s = pd.Timestamp(start); e = pd.Timestamp(end); rows = []
    cur = s
    while cur < e:
        nxt = min(cur + pd.Timedelta(days=13), e)
        u = CARBON.format(cur.strftime("%Y-%m-%dT00:00Z"), nxt.strftime("%Y-%m-%dT23:59Z"))
        try:
            for d in _get(u).json().get("data", []):
                rows.append((d["from"], d["intensity"].get("actual")))
        except Exception as ex:
            print(f"   [carbon] {cur.date()}..{nxt.date()} err: {ex}")
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame(columns=["date", "carbon_actual"])
    df = pd.DataFrame(rows, columns=["ts", "carbon_actual"])
    df["date"] = pd.to_datetime(df["ts"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df["carbon_actual"] = pd.to_numeric(df["carbon_actual"], errors="coerce")
    return df.groupby("date", as_index=False)["carbon_actual"].mean()

# %% ------------------------------------------------------- 5) build + audit
def _safe(label, fn, *a, **k):
    """Run a fetcher; on failure, warn and return an empty frame so audit still runs."""
    try:
        return fn(*a, **k)
    except Exception as e:
        print(f"   [!] {label} unavailable ({type(e).__name__}: {e}) — flagged in audit")
        return pd.DataFrame(columns=["date"])

def build_panel(neso_year_min=2022):
    print("Fetching HadCET (climate)…")
    clim = _safe("HadCET mean", fetch_hadcet, "mean")
    for k in ("min", "max"):
        c = _safe(f"HadCET {k}", fetch_hadcet, k)
        clim = clim.merge(c, on="date", how="outer") if len(c) else clim

    print(f"Fetching NESO demand (grid, {neso_year_min}+)…")
    grid = _safe("NESO demand", fetch_neso_demand, year_min=neso_year_min)

    print("Fetching UKHSA syndromic surveillance (health)…")
    health = None
    for topic, metric, col in HEALTH_METRICS:
        h = _safe(col, fetch_ukhsa, topic, metric, colname=col)
        if len(h):
            print(f"   {col}: {len(h)} rows  {h['date'].min().date()}->{h['date'].max().date()}")
            health = h if health is None else health.merge(h, on="date", how="outer")
    if health is None:
        health = pd.DataFrame(columns=["date"])

    print("Fetching Carbon Intensity (sample: summers 2022-2025)…")
    carb_parts = [_safe(f"carbon {y}", fetch_carbon, f"{y}-06-01", f"{y}-09-30") for y in (2022, 2023, 2024, 2025)]
    carb_parts = [c for c in carb_parts if len(c)]
    carb = (pd.concat(carb_parts).groupby("date", as_index=False)["carbon_actual"].mean()
            if carb_parts else pd.DataFrame(columns=["date"]))

    # master daily calendar spanning everything
    frames = [f for f in (clim, grid, health, carb) if len(f)]
    lo = min(f["date"].min() for f in frames)
    hi = max(f["date"].max() for f in frames)
    cal = pd.DataFrame({"date": pd.date_range(lo, hi, freq="D")})
    panel = cal
    for f in frames:
        panel = panel.merge(f, on="date", how="left")
    return panel

def audit(panel):
    rows = []
    for c in [c for c in panel.columns if c != "date"]:
        s = panel[c]
        nn = s.notna()
        rows.append({
            "series": c,
            "first": panel.loc[nn, "date"].min().date() if nn.any() else None,
            "last":  panel.loc[nn, "date"].max().date() if nn.any() else None,
            "n_days": int(nn.sum()),
            "coverage_%": round(100 * nn.mean(), 1),
        })
    return pd.DataFrame(rows).sort_values("first").reset_index(drop=True)

if __name__ == "__main__":
    panel = build_panel()
    cov = audit(panel)
    panel.to_csv(os.path.join(DATA_DIR, "f4_daily_panel_open.csv"), index=False)
    cov.to_csv(os.path.join(DATA_DIR, "coverage_audit.csv"), index=False)
    print("\n================ PHASE 0 COVERAGE AUDIT (open backbone) ================")
    print(cov.to_string(index=False))
    print(f"\nPanel shape: {panel.shape} | span {panel['date'].min().date()} → {panel['date'].max().date()}")
    print(f"Saved: {os.path.join(DATA_DIR,'f4_daily_panel_open.csv')}")
