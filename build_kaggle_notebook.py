"""Generate the FAIR-TEST Kaggle notebook for the Phase-3 TSFM shared-encoder question.
Run locally: `python build_kaggle_notebook.py` -> writes kaggle_phase3_tsfm.ipynb

Decisive design: identical rows / folds / head; only the INPUTS differ.
  A) features only          (baseline floor)
  B) TSFM embedding only     (frozen encoder)
  C) TSFM embedding + features  (incremental-value test: does the embedding ADD anything?)
Bootstrap 95% CIs on every AUPRC; 14-day context (fixes the L=1 blank); NESO date hygiene.
"""
import json, os

md_intro = r"""# F4 — Phase 3 FAIR TEST: does a pretrained TSFM embedding add value? (GB pilot)

The first run showed a frozen general TSFM did **not** beat engineered heat features — but
that test was stacked against it (raw windows vs domain features) and L=1 was blank. This
notebook runs the **decisive** comparison: identical rows, folds, and head — only the inputs differ.

| model | inputs |
|---|---|
| **A** | engineered heat features only (the floor) |
| **B** | TSFM embedding only (Chronos frozen, full dims) |
| **B5** | TSFM embedding only, **PCA-reduced to 5 dims** |
| **C** | TSFM embedding **+** features (full dims) |
| **D** | **PCA-embedding + features** ← decisive: dimensionality confound removed |

**Decision logic (keyed on D, per lead):**
- **D's lower CI > A's point** → the (compressed) embedding *adds* real information → N6 revives.
- **D ≈ A (CIs overlap)** → embedding is *redundant even after PCA* → **specialization-beats-scale** (F3), **airtight**.

The PCA step (fit inside each CV fold, leakage-safe) removes the "32 dims vs 21 positives" confound that made the raw embedding *hurt* at L=1 in the first fair test.

Fixes vs first run: 14-day context (no more blank L=1), **bootstrap 95% CIs** on every AUPRC,
NESO date `format="mixed"` + drop future-dated rows.

### Before you run: Internet **ON**, Accelerator **GPU (T4/P100)**, then Run All."""

c_install = r"""import subprocess, sys, warnings
warnings.filterwarnings("ignore")
subprocess.run([sys.executable,"-m","pip","-q","install","chronos-forecasting","psutil"], check=False)
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""

c_fetch = r'''import io, time
import numpy as np, pandas as pd, requests
S = requests.Session(); S.headers.update({"User-Agent":"F4/kaggle-fair"})
def GET(u, **k):
    k.setdefault("timeout",120)
    for a in range(3):
        try:
            r=S.get(u,**k); r.raise_for_status(); return r
        except Exception as e:
            last=e; time.sleep(2*(a+1))
    raise last

def hadcet(kind):
    f={"mean":"meantemp","max":"maxtemp"}[kind]+"_daily_totals.txt"
    txt=GET(f"https://www.metoffice.gov.uk/hadobs/hadcet/data/{f}").text
    rows=[ln.split() for ln in txt.splitlines() if ln.strip() and not ln.lower().startswith("date")]
    df=pd.DataFrame([(r[0],r[1]) for r in rows if len(r)>=2], columns=["date",f"cet_{kind}"])
    df["date"]=pd.to_datetime(df["date"],errors="coerce"); df[f"cet_{kind}"]=pd.to_numeric(df[f"cet_{kind}"],errors="coerce")
    return df.dropna(subset=["date"])

def neso_demand(year_min=2015):
    pkg=GET("https://api.neso.energy/api/3/action/package_show",params={"id":"historic-demand-data"}).json()["result"]
    frames=[]
    for res in pkg["resources"]:
        if res.get("format","").upper()!="CSV": continue
        yr="".join(c for c in res.get("name","") if c.isdigit())[:4]
        if not yr.isdigit() or int(yr)<year_min: continue
        try:
            d=pd.read_csv(io.BytesIO(GET(res["url"]).content)); d.columns=[c.strip().upper() for c in d.columns]
            if "ND" not in d.columns: continue
            d["date"]=pd.to_datetime(d["SETTLEMENT_DATE"],format="mixed",dayfirst=True,errors="coerce")
            d["ND"]=pd.to_numeric(d["ND"],errors="coerce")
            frames.append(d.groupby("date")["ND"].agg(nd_peak="max",nd_mean="mean").reset_index())
        except Exception as e: print("neso skip",res.get("name"),e)
    g=pd.concat(frames).dropna(subset=["date"]).sort_values("date") if frames else pd.DataFrame(columns=["date"])
    return g[g["date"]<=pd.Timestamp.today().normalize()]   # drop future-dated settlement rows

UK="https://api.ukhsa-dashboard.data.gov.uk"
def ukhsa(topic,metric,col):
    url=f"{UK}/themes/climate_and_environment/sub_themes/seasonal_environmental/topics/{topic}/geography_types/Nation/geographies/England/metrics/{metric}"
    out=[]; params={"page_size":365}
    while url:
        j=GET(url,params=params).json(); out+=j.get("results",[]); url=j.get("next"); params=None
    df=pd.DataFrame(out)[["date","metric_value"]].rename(columns={"metric_value":col})
    df["date"]=pd.to_datetime(df["date"],errors="coerce"); return df.dropna(subset=["date"])

print("Fetching HadCET / NESO / UKHSA ...")
clim=hadcet("mean").merge(hadcet("max"),on="date",how="outer")
grid=neso_demand()
health=ukhsa("heat-or-sunstroke","heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay","ed_heat_count")
health=health.merge(ukhsa("heat-or-sunstroke","heat-or-sunstroke_syndromic_emergencyDepartment_baselineCountsByDay","ed_heat_baseline"),on="date",how="outer")
panel=clim.merge(grid,on="date",how="outer").merge(health,on="date",how="outer").sort_values("date")
print("panel", panel.shape, panel["date"].min().date(), "->", panel["date"].max().date())'''

c_features = r'''p=panel.sort_values("date").reset_index(drop=True)
doy=p["date"].dt.dayofyear
p["sin_doy"]=np.sin(2*np.pi*doy/365.25); p["cos_doy"]=np.cos(2*np.pi*doy/365.25)
p["heat_deg"]=(p["cet_max"]-20).clip(lower=0)
p["heat_cum3"]=p["heat_deg"].rolling(3,min_periods=1).sum(); p["heat_cum7"]=p["heat_deg"].rolling(7,min_periods=1).sum()
hot=(p["cet_max"]>=25).astype(int); run=hot.groupby((hot!=hot.shift()).cumsum()).cumsum()
p["heatwave_flag"]=((hot==1)&(run>=3)).astype(int)
for c in ["cet_max","cet_mean","heat_deg"]:
    for L in (1,2,3,7): p[f"{c}_lag{L}"]=p[c].shift(L)
p["ed_excess"]=p["ed_heat_count"]-p["ed_heat_baseline"]
p=p[p["date"].dt.month.isin([6,7,8,9])].reset_index(drop=True)
thr=p["ed_excess"].quantile(0.90); p["health_red"]=(p["ed_excess"]>=thr).astype(int)
FEATS=[c for c in p.columns if any(c.endswith(f"lag{L}") for L in (1,2,3,7))]+["sin_doy","cos_doy","heat_cum3","heat_cum7","heatwave_flag"]
p=p.dropna(subset=["ed_excess"]).reset_index(drop=True)
print("model rows", len(p), "| health_red rate", round(p["health_red"].mean(),3), "| positives", int(p["health_red"].sum()))'''

c_helpers = r'''from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score

def boot_ci(y,p,fn,B=2000,seed=0):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(B):
        i=rng.integers(0,len(y),len(y))
        if len(np.unique(y[i]))<2: continue
        out.append(fn(y[i],p[i]))
    return (np.percentile(out,2.5),np.percentile(out,97.5)) if out else (np.nan,np.nan)

def make_est(kind, cols, pca_dims=None, emb_cols=None):
    head=LogisticRegression(max_iter=2000,C=0.5) if kind=="clf" else Ridge(alpha=5.0)
    if pca_dims and emb_cols:                              # PCA the embedding block only (leakage-safe: fit in-fold)
        zc=[c for c in cols if c in emb_cols]; oc=[c for c in cols if c not in emb_cols]
        k=min(pca_dims, len(zc))
        pre=ColumnTransformer([
            ("emb",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("p",PCA(n_components=k))]),zc),
            ("oth",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),oc)])
        return Pipeline([("pre",pre),("m",head)])
    return Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",head)])

def eval_cv(M, cols, target, lead, kind="clf", n_splits=5, gap=7, pca_dims=None, emb_cols=None):
    d=M[["date"]+cols+[target]].copy(); d["y"]=d[target].shift(-lead)
    d=d.dropna(subset=["y"]).reset_index(drop=True)
    tss=TimeSeriesSplit(n_splits=n_splits,gap=gap); Y=[];P=[]
    for tr,te in tss.split(d):
        a,b=d.iloc[tr],d.iloc[te]
        if kind=="clf" and a["y"].nunique()<2: continue
        est=make_est(kind,cols,pca_dims,emb_cols); est.fit(a[cols],a["y"])
        P+=list(est.predict_proba(b[cols])[:,1] if kind=="clf" else est.predict(b[cols])); Y+=list(b["y"])
    Y,P=np.array(Y),np.array(P)
    if kind=="clf":
        sc=average_precision_score(Y,P) if Y.sum()>=2 else np.nan
        lo,hi=boot_ci(Y,P,average_precision_score)
        return dict(n=len(Y),pos=int(Y.sum()),score=sc,lo=lo,hi=hi)
    return dict(n=len(Y),score=r2_score(Y,P) if len(Y) else np.nan)'''

c_embed = r'''import torch
from chronos import BaseChronosPipeline
dev="cuda" if torch.cuda.is_available() else "cpu"
pipe=BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small",
        device_map=dev, torch_dtype=torch.bfloat16 if dev=="cuda" else torch.float32)
CONTEXT=14; DRIVERS=["cet_max","cet_mean"]
def embed_table(df):
    d=df.sort_values("date").reset_index(drop=True); drv=d[DRIVERS].ffill().bfill().values
    idx=[t for t in range(CONTEXT,len(d)) if not np.isnan(drv[t-CONTEXT:t]).any()]
    Z=[]
    for j in range(len(DRIVERS)):
        ctx=[torch.tensor(drv[t-CONTEXT:t,j],dtype=torch.float32) for t in idx]
        embs=[]
        for i in range(0,len(ctx),128):
            e,_=pipe.embed(ctx[i:i+128]); embs.append(e.mean(dim=1).float().cpu().numpy())
        Z.append(np.concatenate(embs,axis=0))
    E=pd.DataFrame(np.concatenate(Z,axis=1)).add_prefix("z")
    return pd.concat([d.loc[idx,["date"]].reset_index(drop=True), E], axis=1)

print(f"Embedding {len(DRIVERS)} drivers x {CONTEXT}d windows with Chronos on {dev} ...")
enc=embed_table(p); ZC=[c for c in enc.columns if c.startswith("z")]
M=p.merge(enc,on="date",how="inner")          # identical rows for A/B/C
print("embedding dim", len(ZC), "| merged rows", len(M), "| positives", int(M["health_red"].sum()))'''

c_fair = r'''PCA_K=5
def band(r): return f"{r['score']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]" if r['score']==r['score'] else "  n/a  "
print("="*78)
print(f"FAIR TEST + PCA BULLETPROOF — health-red AUPRC (rolling-origin CV, 95% CI)")
print("Models: A=features  B=emb(full)  B5=emb(PCA-%d)  C=emb+feat  D=PCA-emb+feat" % PCA_K)
print("="*78)
rows=[]
for lead in (1,3,7):
    A =eval_cv(M,FEATS,"health_red",lead)
    B =eval_cv(M,ZC,"health_red",lead)
    B5=eval_cv(M,ZC,"health_red",lead,pca_dims=PCA_K,emb_cols=ZC)
    C =eval_cv(M,FEATS+ZC,"health_red",lead)
    D =eval_cv(M,FEATS+ZC,"health_red",lead,pca_dims=PCA_K,emb_cols=ZC)   # decisive: dims-confound removed
    if any(np.isnan(x['score']) for x in (A,D)): verdict="inconclusive"
    elif D['lo']>A['score']:                     verdict="PCA-EMB ADDS VALUE (D>A) -> N6 LIVE"
    elif D['hi']<A['lo']:                         verdict="PCA-emb hurts"
    else:                                         verdict="redundant even after PCA -> BULLETPROOF null"
    print(f"\nL={lead}d  (n={A['n']}, positives={A['pos']})")
    print(f"   A features        {band(A)}")
    print(f"   B emb(full)       {band(B)}")
    print(f"   B5 emb(PCA{PCA_K})     {band(B5)}")
    print(f"   C emb+feat(full)  {band(C)}")
    print(f"   D PCA-emb+feat    {band(D)}   -> {verdict}")
    rows.append(dict(lead=lead,n=A['n'],pos=A['pos'],A=A['score'],A_lo=A['lo'],A_hi=A['hi'],
        B=B['score'],B5=B5['score'],C=C['score'],D=D['score'],D_lo=D['lo'],D_hi=D['hi'],verdict=verdict))

res=pd.DataFrame(rows); res.to_csv("phase3_fairtest_pca_result.csv",index=False)
print("\nSaved phase3_fairtest_pca_result.csv")
print("READ: D is the decisive test (dimensionality confound removed). If every lead is")
print("'BULLETPROOF null', the pretrained embedding adds nothing over heat features even when")
print("compressed -> specialization-beats-scale (F3), airtight. If any 'ADDS VALUE', N6 revives.")'''

cells = [
    {"cell_type":"markdown","metadata":{},"source":md_intro},
    {"cell_type":"code","metadata":{},"source":c_install,"outputs":[],"execution_count":None},
    {"cell_type":"code","metadata":{},"source":c_fetch,"outputs":[],"execution_count":None},
    {"cell_type":"code","metadata":{},"source":c_features,"outputs":[],"execution_count":None},
    {"cell_type":"code","metadata":{},"source":c_helpers,"outputs":[],"execution_count":None},
    {"cell_type":"code","metadata":{},"source":c_embed,"outputs":[],"execution_count":None},
    {"cell_type":"code","metadata":{},"source":c_fair,"outputs":[],"execution_count":None},
]
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
    "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"kaggle_phase3_tsfm.ipynb")
with open(out,"w",encoding="utf-8") as f: json.dump(nb,f,indent=1)
print("wrote",out)
