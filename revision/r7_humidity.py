"""Revision analysis 7: humidity / apparent temperature under the prospective protocol.

ERA5 daily max apparent temperature, mean relative humidity and dew point at the
central-England grid point used in the submission (52.5 N, 1.9 W), from the keyless
Open-Meteo ERA5 archive. The fetched series is cached in data/era5_humidity_cet.csv so the
analysis reruns offline. Lags are taken on the contiguous daily record (not across the
off-season gap).

Run: python revision/r7_humidity.py
"""
import requests
import numpy as np, pandas as pd
from common import *

CACHE = os.path.join(ROOT, "data", "era5_humidity_cet.csv")
if not os.path.exists(CACHE):
    j = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
        "latitude": 52.5, "longitude": -1.9, "start_date": "2024-05-01", "end_date": "2026-07-31",
        "daily": "temperature_2m_max,apparent_temperature_max,relative_humidity_2m_mean,dew_point_2m_mean",
        "timezone": "UTC"}).json()
    om = pd.DataFrame(j["daily"]).rename(columns={"time": "date"}); om.to_csv(CACHE, index=False)
om = pd.read_csv(CACHE, parse_dates=["date"]).rename(columns={
    "temperature_2m_max": "om_tmax", "apparent_temperature_max": "om_app",
    "relative_humidity_2m_mean": "om_rh", "dew_point_2m_mean": "om_dew"})
om = om.set_index("date").asfreq("D").reset_index()
om["om_appexc"] = om["om_app"] - om["om_tmax"]
HUM = []
for c in ("om_app", "om_rh", "om_appexc"):
    for L in (1, 3, 7):
        om[f"{c}_lag{L}"] = om[c].shift(L); HUM.append(f"{c}_lag{L}")
ME = M.merge(om[["date"] + HUM], on="date", how="left")
print("humidity coverage:", ME[HUM].notna().all(axis=1).sum(), "of", len(ME))

rows = []
for L in LEADS:
    ya, pa, _, da = prospective_oof(ME, FEATS, L, hist=M)
    yh, ph, _, dh = prospective_oof(ME, FEATS + HUM, L, hist=M)
    assert (da == dh).all()
    d_ap = ap(yh, ph) - ap(ya, pa)
    lo, hi = boot_stat(lambda i: ap(yh[i], ph[i]) - ap(ya[i], pa[i]), len(ya), B=2000)
    blo, bhi = boot_stat(lambda i: ap(yh[i], ph[i]) - ap(ya[i], pa[i]), len(ya), B=2000, block=14)
    r = paired_dnb(yh, ph, dh, ya, pa, da)
    rows.append(dict(lead=L, AUPRC_drybulb=round(ap(ya, pa), 3), AUPRC_plus_humidity=round(ap(yh, ph), 3),
                     dAUPRC=round(d_ap, 3), lo=round(lo, 3), hi=round(hi, 3), blk_lo=round(blo, 3), blk_hi=round(bhi, 3),
                     dNB_humidity_minus_drybulb=r["dNB"], dNB_lo=r["lo"], dNB_hi=r["hi"]))
out = pd.DataFrame(rows); save(out, "R7_humidity_incremental.csv"); print(out.to_string())
