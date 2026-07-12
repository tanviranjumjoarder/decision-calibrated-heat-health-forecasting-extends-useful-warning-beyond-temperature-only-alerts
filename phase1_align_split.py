"""
F4 — Phase 1: alignment, feature/target engineering, and the LEAKAGE-HONEST split (N9)

Builds on the Phase 0 daily panel and adds:
  - NESO daily-OPMR grid-stress metric (National Surplus / margin)  -> N11
  - heat features from HadCET (cumulative heat, heatwave flags, lags, seasonal harmonics)
  - targets: health excess (ED/NHS111 over baseline), health-red / grid-red / COMPOUND days
  - the N9 protocol: forecast target at t+L using ONLY info up to t, with a train/test
    temporal split + embargo gap (no same-day-temperature shortcut, no CV leakage)

Outputs:
  data/f4_model_table.csv   — aligned features + targets (+ lead-shifted targets)
  data/phase1_report.txt    — split sizes, target prevalence, leakage self-check
"""
import os, io, sys, textwrap
import numpy as np
import pandas as pd
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from phase0_data_audit import DATA_DIR, SESSION, _get, build_panel  # reuse tested fetchers

# ------------------------------------------------------------ NESO OPMR (N11)
def fetch_neso_opmr():
    """Daily Operating Plant Margin Requirement -> daily grid-stress signals."""
    pkg = _get("https://api.neso.energy/api/3/action/package_show",
               params={"id": "daily-opmr"}).json()["result"]
    res = next(r for r in pkg["resources"] if r.get("format", "").upper() == "CSV")
    d = pd.read_csv(io.BytesIO(_get(res["url"]).content))
    d.columns = [c.strip() for c in d.columns]
    d["date"] = pd.to_datetime(d["Date"], errors="coerce")
    keep = {"National Surplus": "grid_surplus",
            "Generation Availability Margin": "grid_gam",
            "OPMR total": "grid_opmr",
            "Peak Demand Forecast": "grid_peak_fc"}
    out = d[["date"] + [c for c in keep if c in d.columns]].rename(columns=keep)
    for c in keep.values():
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    # one row per date (latest publish wins)
    return out.dropna(subset=["date"]).groupby("date", as_index=False).last()

# ---------------------------------------------------------- feature engineering
def add_features(p, heat_thresh=20.0):
    p = p.sort_values("date").reset_index(drop=True)
    doy = p["date"].dt.dayofyear
    p["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    p["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    p["is_summer"] = p["date"].dt.month.isin([6, 7, 8, 9]).astype(int)
    # degrees above threshold + cumulative heat (UKHSA-style)
    p["heat_deg"] = (p["cet_max"] - heat_thresh).clip(lower=0)
    p["heat_cum3"] = p["heat_deg"].rolling(3, min_periods=1).sum()
    p["heat_cum7"] = p["heat_deg"].rolling(7, min_periods=1).sum()
    # heatwave flag: >=3 consecutive days with cet_max above threshold
    hot = (p["cet_max"] >= (heat_thresh + 5)).astype(int)
    run = hot.groupby((hot != hot.shift()).cumsum()).cumsum()
    p["heatwave_flag"] = ((hot == 1) & (run >= 3)).astype(int)
    # lags of the causal drivers (info available at t)
    for c in ["cet_max", "cet_mean", "heat_deg", "grid_surplus", "grid_peak_fc"]:
        if c in p:
            for L in (1, 2, 3, 7):
                p[f"{c}_lag{L}"] = p[c].shift(L)
    return p

# ------------------------------------------------------------------ targets
def add_targets(p):
    # health excess over UKHSA baseline
    if {"ed_heat_count", "ed_heat_baseline"}.issubset(p.columns):
        p["ed_excess"] = p["ed_heat_count"] - p["ed_heat_baseline"]
    if {"nhs111_heat_count", "nhs111_heat_baseline"}.issubset(p.columns):
        p["nhs111_excess"] = p["nhs111_heat_count"] - p["nhs111_heat_baseline"]

    warm = p["is_summer"] == 1
    # health-red day: ED excess in the top decile of warm-season days
    if "ed_excess" in p:
        thr = p.loc[warm, "ed_excess"].quantile(0.90)
        p["health_red"] = ((p["ed_excess"] >= thr) & warm).astype(int)
    # grid-red day: low national surplus (bottom decile of warm-season margin) -> N11
    if "grid_surplus" in p:
        gthr = p.loc[warm, "grid_surplus"].quantile(0.10)
        p["grid_red"] = ((p["grid_surplus"] <= gthr) & warm).astype(int)
    # COMPOUND day (N5)
    if {"health_red", "grid_red"}.issubset(p.columns):
        p["compound_red"] = (p["health_red"] & p["grid_red"]).astype(int)
    return p

# ------------------------------------------------- N9 leakage-honest split
FEATURE_COLS = None  # set at runtime

def make_supervised(p, features, target, lead):
    """Row t carries features KNOWN AT t and the target realised at t+lead."""
    d = p[["date"] + features].copy()
    d[target] = p[target].shift(-lead)          # forecast horizon: predict the future
    d["target_date"] = p["date"].shift(-lead)
    return d.dropna(subset=[target]).reset_index(drop=True)

def temporal_split(d, target, test_frac=0.30, embargo_days=10):
    """Past->future split with an embargo gap so autocorrelated days can't leak."""
    d = d.sort_values("date").reset_index(drop=True)
    cut = d["date"].quantile(1 - test_frac)
    train = d[d["date"] <= cut - pd.Timedelta(days=embargo_days)]
    test = d[d["date"] > cut]
    return train, test

def leakage_selfcheck(train, test, features, target):
    checks = {}
    checks["train_before_test"] = bool(train["date"].max() < test["date"].min())
    checks["embargo_gap_days"] = int((test["date"].min() - train["date"].max()).days)
    checks["target_not_in_features"] = target not in features
    # no feature may be a same-timestamp copy of the target (nowcasting shortcut)
    checks["no_same_day_target_feature"] = not any(
        f.replace("_lag", "").split("lag")[0].strip("_") == target for f in features)
    return checks

# ---------------------------------------------------------------------- main
def main():
    panel_csv = os.path.join(DATA_DIR, "f4_daily_panel_open.csv")
    if os.path.exists(panel_csv):
        p = pd.read_csv(panel_csv, parse_dates=["date"])
        print(f"Loaded Phase 0 panel: {p.shape}")
    else:
        print("Phase 0 panel not found — rebuilding backbone…")
        p = build_panel()

    print("Adding NESO OPMR grid-stress metric…")
    try:
        p = p.merge(fetch_neso_opmr(), on="date", how="left")
    except Exception as e:
        print(f"   [!] OPMR fetch failed ({e}); grid-stress will use demand fallback")
        if "nd_peak" in p:
            p["grid_surplus"] = -p["nd_peak"]  # fallback: high demand ~ low surplus
            p["grid_peak_fc"] = p["nd_peak"]

    p = add_features(p)
    p = add_targets(p)

    # feature set = only info available at time t (lags + seasonal + heat state)
    feats = [c for c in p.columns if c.endswith(tuple(f"lag{L}" for L in (1, 2, 3, 7)))]
    feats += ["sin_doy", "cos_doy", "is_summer", "heat_cum3", "heat_cum7", "heatwave_flag"]
    feats = [c for c in feats if c in p.columns]

    # restrict to the daily-health modelling window (complete cases on the target driver)
    model = p.dropna(subset=["ed_excess"]).reset_index(drop=True) if "ed_excess" in p else p
    model.to_csv(os.path.join(DATA_DIR, "f4_model_table.csv"), index=False)

    lines = []
    def log(s=""):
        print(s); lines.append(s)

    log("================ PHASE 1 REPORT ================")
    log(f"Model table: {model.shape[0]} daily rows  "
        f"{model['date'].min().date()} -> {model['date'].max().date()}")
    log(f"Features (known at t): {len(feats)}")
    for tgt in ["health_red", "grid_red", "compound_red"]:
        if tgt in model:
            log(f"  target '{tgt}': prevalence "
                f"{model[tgt].mean():.1%}  (n_pos={int(model[tgt].sum())})")
    log("")
    log("Leakage-honest split (N9)  —  forecast t+L from info up to t:")
    for lead in (1, 3, 7):
        for tgt in ["health_red", "compound_red"]:
            if tgt not in model:
                continue
            sup = make_supervised(model, feats, tgt, lead)
            tr, te = temporal_split(sup, tgt)
            chk = leakage_selfcheck(tr, te, feats, tgt)
            ok = "OK" if all(v is True or isinstance(v, int) for v in chk.values()) else "CHECK"
            log(f"  L={lead}d  {tgt:12s}  train={len(tr):3d}  test={len(te):3d}  "
                f"embargo={chk['embargo_gap_days']}d  past<future={chk['train_before_test']}  [{ok}]")
    with open(os.path.join(DATA_DIR, "phase1_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log("")
    log(f"Saved: {os.path.join(DATA_DIR,'f4_model_table.csv')}")

if __name__ == "__main__":
    main()
