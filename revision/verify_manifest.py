"""Check (or, with --write, rebuild) data/MANIFEST.csv: every input file read by the revision
scripts, with its role, source, retrieval date and SHA-256 hash.

    python revision/verify_manifest.py          # fail if any listed file is missing or changed
    python revision/verify_manifest.py --write  # recompute hashes after a deliberate data update
"""
import csv, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = os.path.join(ROOT, "data", "MANIFEST.csv")
FIELDS = ["path", "role", "used_by", "source", "retrieved", "sha256"]

UKHSA = "https://api.ukhsa-dashboard.data.gov.uk (theme climate_and_environment, heat-or-sunstroke ED counts and baseline)"
SPEC = [
    ("results/f4_daily_panel.csv", "Great Britain daily analysis snapshot to 28 Jun 2026: HadCET Tmax/Tmean, NESO surplus and peak demand, UKHSA ED count and expected count",
     "common.py (r1-r10, make_figures)",
     "Met Office HadCET daily files; NESO data portal (historic demand, day-ahead margin); " + UKHSA + "; assembled by legacy/phase1_align_split.py",
     "snapshot committed 2026-07-12"),
    ("results/phase10_spain_weekly.csv", "Spain weekly snapshot 2015-2026: Eurostat deaths and Serfling excess, ERA5 4-city weighted Tmax, apparent temperature, RH, REE peak demand",
     "r5_dependence.py, r6_spain.py, make_figures.py",
     "Eurostat demo_r_mwk_ts; Open-Meteo ERA5 archive (Madrid, Barcelona, Valencia, Seville); REE REData API",
     "snapshot committed 2026-07-12"),
    ("data/era5_humidity_cet.csv", "ERA5 daily humidity and apparent temperature at 52.5N 1.9W",
     "r7_humidity.py",
     "https://archive-api.open-meteo.com/v1/archive (ERA5)", "snapshot committed 2026-12-03"),
    ("data/openmeteo_previous_runs_ecmwf_ifs025_hourly.csv", "Archived hourly ECMWF IFS 0.25 deg 2-m temperature at fixed leads of 1-7 days (valid time Europe/London, model identifier), 52.5N 1.9W, 1 Jan 2024 - 30 Sep 2026",
     "forecasts.py (r3_mechanism, r10_holdout_2026, r11_robustness)", None, None),
    ("data/holdout_2026/ed_heat_count.csv", "UKHSA ED heat/sunstroke counts for the 2026 hold-out (downloaded after the protocol was frozen)",
     "r10_holdout_2026.py", None, None),
    ("data/holdout_2026/ed_heat_baseline.csv", "UKHSA ED expected counts for the 2026 hold-out", "r10_holdout_2026.py", None, None),
    ("data/holdout_2026/hadcet_max.csv", "HadCET daily maximum temperature, 2026 hold-out", "r10_holdout_2026.py", None, None),
    ("data/holdout_2026/hadcet_mean.csv", "HadCET daily mean temperature, 2026 hold-out", "r10_holdout_2026.py", None, None),
    ("results/phase9_regional_coupling.csv", "Secondary: aggregate region-matched heat-ED correlations (9 UKHSA regions); raw regional downloads not archived",
     "make_figures.py (Fig. 13b)", "UKHSA dashboard regional ED series and regional temperature; produced by the original notebook (legacy/build_full_notebook.py)", "snapshot committed 2026-07-12"),
    ("results/phase6_equity_by_decile.csv", "Secondary: aggregate heat-mortality slope by IMD decile; raw ONS download not archived",
     "make_figures.py (Fig. 13c)", "ONS weekly deaths by IMD decile; produced by the original notebook (legacy/build_full_notebook.py)", "snapshot committed 2026-07-12"),
    ("results/phase11_multicountry.csv", "Context: aggregate summer heat-excess mortality correlations, 14 countries; raw downloads not archived",
     "make_figures.py (Fig. 14, Table 13)", "Eurostat demo_r_mwk_ts and Open-Meteo ERA5; produced by legacy/phase11_multicountry.py", "snapshot committed 2026-07-12"),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build():
    rows = []
    for path, role, used, src, ret in SPEC:
        full = os.path.join(ROOT, path)
        meta = full + ".meta.json"
        if os.path.exists(meta):
            m = json.load(open(meta))
            src = src or m["url"]; ret = ret or (m["retrieved_utc"] + " UTC")
        rows.append(dict(path=path, role=role, used_by=used, source=src, retrieved=ret, sha256=sha(full)))
    return rows


if __name__ == "__main__":
    if "--write" in sys.argv:
        rows = build()
        with open(MAN, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
        print(f"wrote {MAN} ({len(rows)} files)")
        sys.exit(0)
    bad = 0
    for r in csv.DictReader(open(MAN)):
        full = os.path.join(ROOT, r["path"])
        if not os.path.exists(full):
            print("MISSING", r["path"]); bad += 1
        elif sha(full) != r["sha256"]:
            print("CHANGED", r["path"]); bad += 1
    if bad:
        sys.exit(f"{bad} input file(s) differ from data/MANIFEST.csv")
    print("All input files match data/MANIFEST.csv")
