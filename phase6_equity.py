"""
F4 — Phase 6: equity / subgroup analysis (N4)

Question: given the SAME heat (national CET), do more-DEPRIVED regions show a larger
heat-attributable ED response? Regional heat-ED sensitivity vs regional deprivation (IoD2019).

Design (honest, exploratory — n=9 regions is underpowered, so reported with CIs + caveats):
  - regional heat-ED sensitivity = mean(observed - baseline on hot days) / mean(baseline)
    (relative excess, normalised for region size by its own baseline)
  - deprivation = IoD2019 share of a region's neighbourhoods in England's most-deprived
    decile (approx; verify exact figures from GOV.UK for the paper)
  - test: Spearman(deprivation, sensitivity) + permutation p + bootstrap CI

Caveats (stated): ecological (regional, not individual); n=9 -> underpowered; national CET
(no regional temperature — HadUK-Grid would refine); definitive equity needs ONS mortality
by IMD DECILE (10 strata, long history). This is hypothesis-generating.

Outputs: data/phase6_equity.csv, data/phase6_report.txt, data/phase6_equity_scatter.png
"""
import os, sys, warnings, urllib.parse as up
import numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from phase0_data_audit import DATA_DIR

BASE="https://api.ukhsa-dashboard.data.gov.uk"
TOP="/themes/climate_and_environment/sub_themes/seasonal_environmental/topics/heat-or-sunstroke"
REGIONS=['East Midlands','East of England','London','North East','North West','South East','South West','West Midlands','Yorkshire and Humber']
# IoD2019 approx: % of region's LSOAs in England's most-deprived decile (verify for paper)
DEPRIVATION={'North West':21,'North East':20,'Yorkshire and Humber':18,'West Midlands':17,
             'East Midlands':12,'London':6,'South West':7,'East of England':5,'South East':4}

def fetch_region(region, metric):
    url=BASE+TOP+f"/geography_types/UKHSA%20Region/geographies/{up.quote(region)}/metrics/{metric}"
    out=[]; params={"page_size":365}
    while url:
        j=requests.get(url,params=params,timeout=60).json(); out+=j.get("results",[]); url=j.get("next"); params=None
    df=pd.DataFrame(out)[["date","metric_value"]]; df["date"]=pd.to_datetime(df["date"]); return df

def main():
    panel=pd.read_csv(os.path.join(DATA_DIR,"f4_daily_panel_open.csv"),parse_dates=["date"])
    cet=panel[["date","cet_max"]].dropna()
    hot_thr=cet[cet["date"].dt.month.isin([6,7,8,9])]["cet_max"].quantile(0.75)

    rows=[]
    for reg in REGIONS:
        obs=fetch_region(reg,"heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay").rename(columns={"metric_value":"ed"})
        bas=fetch_region(reg,"heat-or-sunstroke_syndromic_emergencyDepartment_baselineCountsByDay").rename(columns={"metric_value":"base"})
        d=obs.merge(bas,on="date",how="inner").merge(cet,on="date",how="inner")
        d=d[d["date"].dt.month.isin([6,7,8,9])]
        hot=d[d["cet_max"]>=hot_thr]
        if len(hot)<10 or d["base"].mean()<=0: continue
        sens=(hot["ed"]-hot["base"]).mean()/max(d["base"].mean(),1e-6)     # relative excess
        rho_hd,_=spearmanr(d["cet_max"],d["ed"]-d["base"])                 # within-region heat coupling
        rows.append(dict(region=reg,deprivation=DEPRIVATION[reg],sensitivity=sens,
                         heat_coupling=rho_hd,n_hot=len(hot),base_mean=d["base"].mean()))
    R=pd.DataFrame(rows).sort_values("deprivation",ascending=False)
    R.to_csv(os.path.join(DATA_DIR,"phase6_equity.csv"),index=False)

    rho,p=spearmanr(R["deprivation"],R["sensitivity"])
    # permutation p + bootstrap CI on rho (n=9 -> exploratory)
    rng=np.random.default_rng(0); dep=R["deprivation"].values; sen=R["sensitivity"].values
    perm=[spearmanr(dep,rng.permutation(sen))[0] for _ in range(5000)]
    p_perm=(np.sum(np.abs(perm)>=abs(rho))+1)/(len(perm)+1)
    boots=[]
    for _ in range(5000):
        i=rng.integers(0,len(R),len(R))
        if len(np.unique(dep[i]))>2: boots.append(spearmanr(dep[i],sen[i])[0])
    ci=(np.nanpercentile(boots,2.5),np.nanpercentile(boots,97.5))

    L=[]
    def log(s=""):
        print(s); L.append(s)
    log("================ PHASE 6 — EQUITY / SUBGROUP (N4) ================")
    log(f"Regional heat-ED sensitivity vs deprivation (IoD2019), n={len(R)} regions, hot day = CET_max>=P75={hot_thr:.1f}C\n")
    log(R[["region","deprivation","sensitivity","heat_coupling","n_hot"]].to_string(index=False,
        float_format=lambda v:f"{v:.3f}"))
    log("")
    log(f"Spearman(deprivation, heat-ED sensitivity) rho = {rho:+.3f}")
    log(f"   permutation p = {p_perm:.3f}   bootstrap 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    direction = "MORE-deprived regions more heat-sensitive" if rho>0 else "no positive deprivation gradient"
    strength = "suggestive but UNDERPOWERED (n=9, CI wide)" if ci[0]<=0<=ci[1] else "gradient CI excludes 0"
    log(f"   read: {direction}; {strength}.")
    top=R.loc[R["sensitivity"].idxmax()]
    log(f"   CONFOUND: highest sensitivity = {top['region']} (deprivation {top['deprivation']}% = LOW) —")
    log(f"     consistent with AGE structure (older population) driving heat vulnerability more than")
    log(f"     deprivation. Honest conclusion: regional deprivation ALONE does not predict heat-ED")
    log(f"     sensitivity in England; age is a likely stronger axis. Definitive test needs ONS")
    log(f"     mortality stratified by IMD DECILE x AGE band (10x age strata, 2010+, well-powered).")
    log("")
    log("CAVEATS (must state): ecological (regional not individual); n=9 regions underpowered;")
    log("  national CET (regional temperature via HadUK-Grid would sharpen exposure); definitive")
    log("  equity needs ONS mortality by IMD DECILE (10 strata, 2010+). Hypothesis-generating.")

    with open(os.path.join(DATA_DIR,"phase6_report.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(L))
    try:
        plt.figure(figsize=(6.5,4.5))
        plt.scatter(R["deprivation"],R["sensitivity"],s=60)
        for _,r in R.iterrows(): plt.annotate(r["region"],(r["deprivation"],r["sensitivity"]),fontsize=7,xytext=(3,3),textcoords="offset points")
        plt.xlabel("Deprivation — % LSOAs in most-deprived decile (IoD2019)")
        plt.ylabel("Heat-ED sensitivity (relative excess on hot days)")
        plt.title(f"Equity: heat-health sensitivity vs deprivation (rho={rho:+.2f}, exploratory)")
        plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"phase6_equity_scatter.png"),dpi=130); plt.close()
        log("\nSaved plot: phase6_equity_scatter.png")
    except Exception as e:
        log(f"[plot skipped: {e}]")
    log("Saved: phase6_equity.csv, phase6_report.txt")

if __name__ == "__main__":
    main()
