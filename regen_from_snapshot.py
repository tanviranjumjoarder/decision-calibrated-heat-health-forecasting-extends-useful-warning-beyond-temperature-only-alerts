"""Offline regeneration of every GB-side result and affected figure from the
committed data snapshot (results/f4_daily_panel.csv and results/phase10_spain_weekly.csv).

Unlike F4_full_research.ipynb this script needs no live data fetch (except the
optional, stable ERA5-archive humidity re-fetch, which is guarded), so a reviewer
without internet can reproduce every headline number exactly.

It uses the leakage-controlled protocol with the corrected, calendar-contiguous
target construction: a supervised pair (t -> t+L) is kept only when day t+L exists
exactly L calendar days after t, so warm-season boundaries never wrap a label from
the following summer into a training or test row.

Run: python regen_from_snapshot.py
"""
import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import genpareto, kendalltau, spearmanr, pearsonr
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, r2_score, brier_score_loss
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEED = 42; np.random.seed(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
def rp(n): return os.path.join(RES, n)
def savecsv(df, n): df.to_csv(rp(n), index=False); print("  csv:", n)

OI = dict(ORANGE="#E69F00", SKY="#56B4E9", GREEN="#009E73", YELLOW="#F0E442",
          BLUE="#0072B2", VERM="#D55E00", PURPLE="#CC79A7", GREY="#4D4D4D", LGREY="#BDBDBD")
ORANGE,SKY,GREEN,YELLOW,BLUE,VERM,PURPLE,GREY,LGREY = (OI[k] for k in
    ("ORANGE","SKY","GREEN","YELLOW","BLUE","VERM","PURPLE","GREY","LGREY"))

# ----------------------------------------------------------------------------
# Phase 1 — features + targets from the frozen daily panel
# ----------------------------------------------------------------------------
panel = pd.read_csv(rp("f4_daily_panel.csv"), parse_dates=["date"])
p = panel.sort_values("date").reset_index(drop=True)
doy = p["date"].dt.dayofyear
p["sin_doy"] = np.sin(2*np.pi*doy/365.25); p["cos_doy"] = np.cos(2*np.pi*doy/365.25)
p["heat_deg"] = (p["cet_max"]-20).clip(lower=0)
p["heat_cum3"] = p["heat_deg"].rolling(3, min_periods=1).sum()
p["heat_cum7"] = p["heat_deg"].rolling(7, min_periods=1).sum()
hot = (p["cet_max"] >= 25).astype(int); run = hot.groupby((hot != hot.shift()).cumsum()).cumsum()
p["heatwave_flag"] = ((hot == 1) & (run >= 3)).astype(int)
for c in ["cet_max", "cet_mean", "heat_deg"]:
    for L in (1, 2, 3, 7): p[f"{c}_lag{L}"] = p[c].shift(L)
p["ed_excess"] = p["ed_heat_count"] - p["ed_heat_baseline"]
WARM = [6, 7, 8, 9]
pw = p[p["date"].dt.month.isin(WARM)].reset_index(drop=True)
thr = pw["ed_excess"].quantile(0.90); pw["health_red"] = (pw["ed_excess"] >= thr).astype(int)
gthr = pw["grid_surplus"].quantile(0.10); pw["grid_red"] = (pw["grid_surplus"] <= gthr).astype(int)
FEATS = [c for c in pw.columns if any(c.endswith(f"lag{L}") for L in (1,2,3,7))] + \
        ["sin_doy","cos_doy","heat_cum3","heat_cum7","heatwave_flag"]
M = pw.dropna(subset=["ed_excess"]).reset_index(drop=True)
hha = [c for c in FEATS if c.startswith("cet_max")]
print(f"model rows {len(M)} | health_red {int(M['health_red'].sum())} | features {len(FEATS)}")

# ---- corrected, calendar-contiguous supervised builder ----
def make_sup(df, feats, tgt, lead, extra=None):
    cols = ["date"] + feats + ([extra] if extra else [])
    d = df[cols].copy(); d[tgt] = df[tgt].shift(-lead)
    keep = (df["date"].shift(-lead) - df["date"]).dt.days == lead
    return d[keep].dropna(subset=[tgt]).reset_index(drop=True)

def boot_ci(y, p_, fn, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); o = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        o.append(fn(y[i], p_[i]))
    return (np.percentile(o,2.5), np.percentile(o,97.5)) if o else (np.nan, np.nan)

# ----------------------------------------------------------------------------
# Phase 1b — tails + independence (no target shift; unchanged)
# ----------------------------------------------------------------------------
d0 = M.dropna(subset=["ed_excess","grid_surplus"]).copy(); d0["grid_sev"] = -d0["grid_surplus"]
def gpd_shape(x):
    x = x.dropna().values; u = np.quantile(x, 0.9); e = x[x > u] - u
    return genpareto.fit(e, floc=0)[0] if len(e) >= 15 else np.nan
xi_h = gpd_shape(d0["ed_excess"]); xi_g = gpd_shape(d0["grid_sev"])
tau = kendalltau(d0["ed_excess"], d0["grid_sev"])[0]
print(f"tails: xi_h={xi_h:+.3f} xi_g={xi_g:+.3f} tau={tau:+.3f}")

# ----------------------------------------------------------------------------
# Phase 3 — floor AUPRC + Chronos fair test (A/B/C/D)
# ----------------------------------------------------------------------------
def cv_clf(df, cols, tgt, lead, pca=None, emb=None):
    d = make_sup(df, cols, tgt, lead); Y=[];P=[]
    for a_i,b_i in TimeSeriesSplit(5, gap=7).split(d):
        a,b = d.iloc[a_i], d.iloc[b_i]
        if a[tgt].nunique() < 2: continue
        head = LogisticRegression(max_iter=2000, C=0.5)
        if pca and emb:
            zc=[c for c in cols if c in emb]; oc=[c for c in cols if c not in emb]; k=min(pca,len(zc))
            pre=ColumnTransformer([("e",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("p",PCA(k))]),zc),
                                   ("o",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),oc)])
            est=Pipeline([("pre",pre),("m",head)])
        else:
            est=Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",head)])
        est.fit(a[cols], a[tgt].astype(int)); P+=list(est.predict_proba(b[cols])[:,1]); Y+=list(b[tgt].astype(int))
    Y,P = np.array(Y), np.array(P)
    ap = average_precision_score(Y,P) if Y.sum()>=2 else np.nan; lo,hi = boot_ci(Y,P,average_precision_score)
    return ap,lo,hi

floor = {}
print("floor AUPRC:")
for L in (1,3,7):
    ap,lo,hi = cv_clf(M, FEATS, "health_red", L); floor[L]=ap
    print(f"  L={L} {ap:.3f} [{lo:.3f},{hi:.3f}]")

fair = None
try:
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", torch_dtype=torch.float32)
    # true previous-14-calendar-day contexts from the contiguous daily record (no cross-season wrap)
    CTX=14; DRV=["cet_max","cet_mean"]
    cal = p.set_index("date")[DRV].asfreq("D")
    dates=[dt for dt in M["date"]
           if len(cal.loc[dt-pd.Timedelta(days=CTX):dt-pd.Timedelta(days=1)])==CTX
           and not cal.loc[dt-pd.Timedelta(days=CTX):dt-pd.Timedelta(days=1)].isna().any().any()]
    Z=[]
    for j,dv in enumerate(DRV):
        ctx=[torch.tensor(cal.loc[dt-pd.Timedelta(days=CTX):dt-pd.Timedelta(days=1),dv].values,
                          dtype=torch.float32) for dt in dates]; e=[]
        for i in range(0,len(ctx),128):
            em,_=pipe.embed(ctx[i:i+128]); e.append(em.mean(dim=1).float().cpu().numpy())
        Z.append(np.concatenate(e,axis=0))
    enc=pd.concat([pd.DataFrame({"date":dates}),pd.DataFrame(np.concatenate(Z,axis=1)).add_prefix("z")],axis=1)
    ZC=[c for c in enc.columns if c.startswith("z")]; ME=M.merge(enc,on="date",how="inner")
    print(f"fair-test rows: {len(ME)} of {len(M)}")
    ftrows=[]; fair={}
    print("fair test (A/B/C/D):")
    for L in (1,3,7):
        Af=cv_clf(ME,FEATS,"health_red",L); Bf=cv_clf(ME,ZC,"health_red",L)
        Cf=cv_clf(ME,FEATS+ZC,"health_red",L); D=cv_clf(ME,FEATS+ZC,"health_red",L,pca=5,emb=ZC)
        fair[L]=(Af[0],D[0])
        ftrows.append(dict(lead=L,A_features=round(Af[0],3),A_lo=round(Af[1],3),A_hi=round(Af[2],3),
                           B_emb=round(Bf[0],3),C_emb_feat=round(Cf[0],3),
                           D_pca_emb_feat=round(D[0],3),D_lo=round(D[1],3),D_hi=round(D[2],3)))
        print(f"  L={L} A={Af[0]:.3f} B={Bf[0]:.3f} C={Cf[0]:.3f} D={D[0]:.3f}[{D[1]:.3f},{D[2]:.3f}]")
    savecsv(pd.DataFrame(ftrows), "phase3_fairtest_full.csv")
except Exception as e:
    print("[fair test skipped:", repr(e), "] — keeping committed phase3_fairtest_full.csv")
    ft = pd.read_csv(rp("phase3_fairtest_full.csv")); fair = {int(r.lead):(r.A_features,r.D_pca_emb_feat) for r in ft.itertuples()}

# ----------------------------------------------------------------------------
# Phase 4 — SHAP attribution (no target shift; unchanged)
# ----------------------------------------------------------------------------
import shap
def grp(f): return "temp_heat" if any(k in f for k in ("cet_","heat_","heatwave")) else ("season" if f in ("sin_doy","cos_doy") else "other")
Xh = M[FEATS].fillna(M[FEATS].median())
hm = GradientBoostingClassifier(max_depth=3,n_estimators=200,learning_rate=0.05,random_state=SEED).fit(Xh, M["health_red"])
svh = shap.TreeExplainer(hm).shap_values(Xh); svh = svh[-1] if isinstance(svh,list) else svh
s = pd.Series(np.abs(np.asarray(svh)).mean(0), index=FEATS)
share = 100*s[[f for f in FEATS if grp(f)=="temp_heat"]].sum()/s.sum()
dgd = M.dropna(subset=["nd_peak"]); Xg = dgd[FEATS].fillna(dgd[FEATS].median())
gm = GradientBoostingRegressor(max_depth=3,n_estimators=200,learning_rate=0.05,random_state=SEED).fit(Xg, dgd["nd_peak"])
sg = pd.Series(np.abs(np.asarray(shap.TreeExplainer(gm).shap_values(Xg))).mean(0), index=FEATS)
share_g = 100*sg[[f for f in FEATS if grp(f)=="temp_heat"]].sum()/sg.sum()
print(f"SHAP heat share: health {share:.0f}% grid {share_g:.0f}%")
savecsv(pd.DataFrame({"feature":s.index,"health_importance":s.values,"grid_importance":sg.reindex(s.index).values}), "phase4_shap_importance.csv")

# deployed logistic importance share
Xs = (M[FEATS]-M[FEATS].median())/(M[FEATS].std(ddof=0)+1e-9); Xs = Xs.fillna(0)
lm = LogisticRegression(max_iter=2000,C=0.5).fit(Xs, M["health_red"]); imp = pd.Series(np.abs(lm.coef_[0]), index=FEATS)
sh_l = 100*imp[[f for f in FEATS if grp(f)=="temp_heat"]].sum()/imp.sum()
savecsv(pd.DataFrame([{"model":"logistic_deployed","temp_heat_share_pct":round(float(sh_l),1)},
                      {"model":"gbm_surrogate","temp_heat_share_pct":round(float(share),1)}]), "phase4b_importance_compare.csv")
print(f"deployed logistic share {sh_l:.0f}%")

# ----------------------------------------------------------------------------
# Phase 5 — calibrated alerts + net benefit vs temperature-only
# ----------------------------------------------------------------------------
def oof(df, feats, tgt, lead, cal=True):
    d = make_sup(df, feats, tgt, lead); Y=[];P=[]
    for a_i,b_i in TimeSeriesSplit(5, gap=7).split(d):
        a,b = d.iloc[a_i], d.iloc[b_i]; yt = a[tgt].astype(int)
        if yt.nunique() < 2: continue
        base = Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",LogisticRegression(max_iter=2000,C=0.5))])
        est = CalibratedClassifierCV(base, method="sigmoid", cv=3) if (cal and yt.value_counts().min()>=3) else base
        est.fit(a[feats], yt); P+=list(est.predict_proba(b[feats])[:,1]); Y+=list(b[tgt].astype(int))
    return np.array(Y), np.array(P)
def ece(y,p_,bins=8):
    ed=np.linspace(0,1,bins+1); e=0
    for i in range(bins):
        m=(p_>=ed[i])&(p_<ed[i+1])
        if m.sum(): e+=abs(y[m].mean()-p_[m].mean())*m.sum()
    return e/len(y)
def nb(y,p_,pt):
    pred=p_>=pt; return (pred&(y==1)).sum()/len(y)-(pred&(y==0)).sum()/len(y)*(pt/(1-pt))

alerts={}; oprows=[]; cntrows=[]
print("alerts:")
for L in (1,3,7):
    yF,pF = oof(M,FEATS,"health_red",L); yH,pH = oof(M,hha,"health_red",L)
    base = yF.mean(); pt = min(max(float(base),0.06),0.35)
    rng = np.random.default_rng(SEED)
    dd = [nb(yF[i],pF[i],pt)-nb(yH[i],pH[i],pt) for i in (rng.integers(0,len(yF),len(yF)) for _ in range(3000))]
    lo,hi = np.percentile(dd,2.5), np.percentile(dd,97.5); alerts[L]=(nb(yF,pF,pt)-nb(yH,pH,pt),lo,hi)
    eF = ece(yF,pF); brF = brier_score_loss(yF,pF)
    aF,aH = pF>=pt, pH>=pt
    tpF,fpF = int((aF&(yF==1)).sum()), int((aF&(yF==0)).sum()); tpH,fpH = int((aH&(yH==1)).sum()), int((aH&(yH==0)).sum())
    sig = "SIG" if lo>0 else "ns"
    print(f"  L={L} dNB={alerts[L][0]:+.4f} [{lo:+.4f},{hi:+.4f}] {sig} ECE={eF:.3f} N={len(yF)} red={int(yF.sum())} FULL {tpF}/{fpF} TEMP {tpH}/{fpH}")
    oprows.append(dict(lead=L,dNB=round(alerts[L][0],4),ci_lo=round(lo,4),ci_hi=round(hi,4)))
    cntrows.append(dict(lead=L,n_test=int(len(yF)),red_days=int(yF.sum()),pt=round(pt,3),
                        full_TP=tpF,full_FP=fpF,temp_TP=tpH,temp_FP=fpH,dNB=round(alerts[L][0],4),
                        n_alert_full=int(aF.sum()),n_alert_temp=int(aH.sum())))
savecsv(pd.DataFrame(oprows), "phase5_alerts.csv")
savecsv(pd.DataFrame(cntrows), "phase5_alert_counts.csv")

# decision curve L7
yF,pF = oof(M,FEATS,"health_red",7); yH,pH = oof(M,hha,"health_red",7); base=yF.mean(); gr=np.linspace(0.05,0.4,8)
fig=plt.figure(figsize=(6.5,4.5))
plt.plot(gr,[nb(yF,pF,t) for t in gr],"-o",color=BLUE,label="Calibrated model")
plt.plot(gr,[nb(yH,pH,t) for t in gr],"-s",color=VERM,label="Temperature-only alert")
plt.plot(gr,[base-(1-base)*(t/(1-t)) for t in gr],"--",color=GREY,label="Treat-all"); plt.axhline(0,color="k",lw=.8,label="Treat-none")
plt.xlabel("Threshold probability"); plt.ylabel("Net benefit"); plt.title("Decision curve — health alert at a 7-day lead")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(rp("fig_decision_curve_L7.png"),dpi=150); plt.close(); print("  fig: fig_decision_curve_L7.png")

# ----------------------------------------------------------------------------
# Phase 11-style robustness: calibration slope/intercept, grid skill, threshold,
# ablation, per-fold, DLNM, block bootstrap
# ----------------------------------------------------------------------------
def poof(df, cols, tgt, lead):
    d = make_sup(df, cols, tgt, lead); Y=[];P=[];F=[]
    for k,(a_i,b_i) in enumerate(TimeSeriesSplit(5,gap=7).split(d)):
        a,b = d.iloc[a_i], d.iloc[b_i]
        if a[tgt].nunique()<2: continue
        est=Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",LogisticRegression(max_iter=2000,C=0.5))])
        est.fit(a[cols],a[tgt].astype(int)); P+=list(est.predict_proba(b[cols])[:,1]); Y+=list(b[tgt].astype(int)); F+=[k]*len(b)
    return np.array(Y),np.array(P),np.array(F)
def apc(Y,P,B=600):
    if Y.sum()<2: return np.nan
    ap=average_precision_score(Y,P); return round(ap,3)

# tail dependence (unchanged)
def chi_u(x,y,q):
    fx=pd.Series(x).rank(pct=True).values; fy=pd.Series(y).rank(pct=True).values
    py=np.mean(fy>q); return float(np.mean((fx>q)&(fy>q))/py) if py>0 else np.nan
savecsv(pd.DataFrame([{"quantile":q,"chi_upper":round(chi_u(d0['ed_excess'].values,d0['grid_sev'].values,q),3)} for q in (0.80,0.85,0.90,0.95)]
                     +[{"quantile":"kendall_tau","chi_upper":round(tau,3)}]), "phase_tail_dependence.csv")

# calibration slope/intercept — on the deployed (sigmoid-calibrated) alert's pooled OOF
# predictions, the same prediction set behind the ECE and net-benefit numbers
def logit(p_): p_=np.clip(p_,1e-6,1-1e-6); return np.log(p_/(1-p_))
cr=[]
for L in (1,3,7):
    yc,pc = oof(M,FEATS,"health_red",L)
    lr=LogisticRegression(max_iter=2000,C=1e6).fit(logit(pc).reshape(-1,1),yc)
    cr.append(dict(lead=L,cal_slope=round(float(lr.coef_[0,0]),3),cal_intercept=round(float(lr.intercept_[0]),3),
                   ece=round(ece(yc,pc),3),base=round(float(yc.mean()),3),n=len(yc),pos=int(yc.sum())))
savecsv(pd.DataFrame(cr), "phase5b_calibration.csv"); print("calibration:", cr)

# grid skill vs persistence (calendar-contiguous)
gr_rows=[]
for L in (1,3,7):
    dd = M.dropna(subset=["nd_peak"]).copy()
    dd["fut"] = dd["nd_peak"].shift(-L)
    keep = (dd["date"].shift(-L) - dd["date"]).dt.days == L
    dd = dd[keep].dropna(subset=["fut"]).reset_index(drop=True)
    Yt=[];Pm=[];Pp=[]
    for a_i,b_i in TimeSeriesSplit(5,gap=7).split(dd):
        a,b = dd.iloc[a_i], dd.iloc[b_i]
        est=Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",LinearRegression())]).fit(a[FEATS],a["fut"])
        Pm+=list(est.predict(b[FEATS])); Yt+=list(b["fut"]); Pp+=list(b["nd_peak"])
    Yt,Pm,Pp = np.array(Yt),np.array(Pm),np.array(Pp)
    skill = 1-np.sqrt(np.mean((Yt-Pm)**2))/np.sqrt(np.mean((Yt-Pp)**2))
    gr_rows.append(dict(lead=L,target="nd_peak",R2_model=round(r2_score(Yt,Pm),3),
                        RMSE_model=round(float(np.sqrt(np.mean((Yt-Pm)**2))),0),
                        RMSE_persist=round(float(np.sqrt(np.mean((Yt-Pp)**2))),0),
                        skill_vs_persist=round(float(skill),3),n=len(Yt)))
savecsv(pd.DataFrame(gr_rows), "phase2b_grid_skill.csv"); print("grid skill:", [(r['lead'],r['skill_vs_persist']) for r in gr_rows])

# threshold sensitivity
sr=[]
for q in (0.85,0.90,0.95):
    th=M["ed_excess"].quantile(q); M["_r"]=(M["ed_excess"]>=th).astype(int); row={"quantile":q,"n_pos":int(M["_r"].sum())}
    for L in (1,3,7):
        Y,P,_=poof(M,FEATS,"_r",L); row[f"AUPRC_L{L}"]=apc(Y,P)
    sr.append(row)
savecsv(pd.DataFrame(sr), "phase_threshold_sensitivity.csv")
M.drop(columns=["_r"], inplace=True, errors="ignore")

# ablation
groups={"temp_lags_only":[f for f in FEATS if f.startswith("cet_max_lag")],
        "temp+cumulative":[f for f in FEATS if f.startswith("cet_max_lag")]+["heat_cum3","heat_cum7"],
        "temp+cum+season":[f for f in FEATS if f.startswith("cet_max_lag")]+["heat_cum3","heat_cum7","sin_doy","cos_doy"],
        "full":FEATS}
ab=[]
for nm,cs in groups.items():
    row={"feature_set":nm,"n_feats":len(cs)}
    for L in (1,3,7):
        Y,P,_=poof(M,cs,"health_red",L); row[f"AUPRC_L{L}"]=apc(Y,P)
    ab.append(row)
savecsv(pd.DataFrame(ab), "phase_ablation.csv"); print("ablation:", ab)

# per-fold diagnostics
fd=[]
for L in (1,3,7):
    Y,P,Fo=poof(M,FEATS,"health_red",L)
    for k in np.unique(Fo):
        yk,pk=Y[Fo==k],P[Fo==k]
        fd.append(dict(lead=L,fold=int(k),n=len(yk),pos=int(yk.sum()),
                       AUPRC=round(average_precision_score(yk,pk),3) if len(np.unique(yk))>1 else None))
savecsv(pd.DataFrame(fd), "phase_fold_diagnostics.csv")

# DLNM-style benchmark (build cross-basis lags on the full daily panel, then restrict)
def nsb(x,kn):
    x=np.asarray(x,float); return np.column_stack([x]+[np.clip(x-k,0,None) for k in kn])
kn=[p["cet_max"].quantile(q) for q in (0.5,0.75,0.9)]; lags=list(range(8))
pf=p.copy()
for L in lags: pf[f"tl{L}"]=pf["cet_max"].shift(L)
pf=pf[pf["date"].dt.month.isin(WARM)].dropna(subset=[f"tl{L}" for L in lags]).reset_index(drop=True)
pf["ed_excess"]=pf["ed_heat_count"]-pf["ed_heat_baseline"]
pf=pf.dropna(subset=["ed_excess"]).reset_index(drop=True)
pf["health_red"]=(pf["ed_excess"]>=thr).astype(int)
cb=np.hstack([nsb(pf[f"tl{L}"],kn) for L in lags]); cc=[f"cb{i}" for i in range(cb.shape[1])]
Mcb=pd.concat([pf[["date","health_red"]].reset_index(drop=True),pd.DataFrame(cb,columns=cc)],axis=1)
dl=[]
for L in (1,3,7):
    Y,P,_=poof(M,FEATS,"health_red",L); Yd,Pd,_=poof(Mcb,cc,"health_red",L)
    dl.append(dict(lead=L,AUPRC_our_model=apc(Y,P),AUPRC_DLNM_style=apc(Yd,Pd)))
savecsv(pd.DataFrame(dl), "phase_dlnm_benchmark.csv"); print("DLNM:", dl)

# block bootstrap net benefit L7 — on the same calibrated OOF predictions as the primary endpoint
YF,PF=oof(M,FEATS,"health_red",7); YH,PH=oof(M,hha,"health_red",7); base=YF.mean(); pt=min(max(float(base),0.06),0.35)
rng=np.random.default_rng(SEED); n=len(YF); bl=14; iid=[];blk=[]
for _ in range(3000):
    i=rng.integers(0,n,n); iid.append(nb(YF[i],PF[i],pt)-nb(YH[i],PH[i],pt))
    st=rng.integers(0,n,int(np.ceil(n/bl))); idx=np.concatenate([np.arange(s,s+bl)%n for s in st])[:n]
    blk.append(nb(YF[idx],PF[idx],pt)-nb(YH[idx],PH[idx],pt))
savecsv(pd.DataFrame([{"method":"iid_bootstrap","dNB":round(np.mean(iid),4),"lo":round(np.percentile(iid,2.5),4),"hi":round(np.percentile(iid,97.5),4)},
                      {"method":"block_bootstrap_14d","dNB":round(np.mean(blk),4),"lo":round(np.percentile(blk,2.5),4),"hi":round(np.percentile(blk,97.5),4)}]),
        "phase5c_blockboot.csv")
print(f"blockboot L7: iid[{np.percentile(iid,2.5):+.4f},{np.percentile(iid,97.5):+.4f}] block[{np.percentile(blk,2.5):+.4f},{np.percentile(blk,97.5):+.4f}]")

# heat->demand coupling, season-safe detrend, full demand record, block-bootstrap CI
dd = pw.dropna(subset=["cet_max","nd_peak"]).copy(); dd["yr"]=dd["date"].dt.year
dm = dd.groupby(["yr",dd["date"].dt.dayofweek])["nd_peak"].transform("mean")
tr_ = dd.groupby("yr")["nd_peak"].transform(lambda s: s.rolling(14,min_periods=3,center=True).mean())
th_ = dd.groupby("yr")["cet_max"].transform(lambda s: s.rolling(14,min_periods=3,center=True).mean())
rh_ = dd["cet_max"]-th_; rd_ = (dd["nd_peak"]-dm)-(tr_-dd.groupby("yr")["nd_peak"].transform("mean"))
mk = rh_.notna()&rd_.notna(); xh=rh_[mk].values; xd=rd_[mk].values
r_adj = pearsonr(xh,xd)[0]
rngc=np.random.default_rng(SEED); nC=len(xh); blc=14; rboot=[]
for _ in range(2000):
    st=rngc.integers(0,nC,int(np.ceil(nC/blc))); ix=np.concatenate([np.arange(s,s+blc)%nC for s in st])[:nC]
    rboot.append(pearsonr(xh[ix],xd[ix])[0])
print(f"heat->demand adjusted r = {r_adj:+.3f} [block CI {np.percentile(rboot,2.5):+.3f},{np.percentile(rboot,97.5):+.3f}] n={nC}, {dd['yr'].nunique()} summers")

# BH control on the committed multi-country panel
mc = pd.read_csv(rp("phase11_multicountry.csv")).sort_values("p").reset_index(drop=True)
bh = [row.country for k,row in mc.iterrows() if row.p <= 0.05*(k+1)/len(mc) and row.r>0]
print(f"Benjamini-Hochberg (q=0.05): {len(bh)}/{len(mc)} panel correlations survive")

# Spain pandemic-summer sensitivity from the frozen weekly snapshot
try:
    Msp=pd.read_csv(rp("phase10_spain_weekly.csv"),parse_dates=["monday"])
    Su=Msp[Msp["monday"].dt.month.isin([6,7,8,9])].dropna(subset=["excess","tmax"])
    yrs=Su["monday"].dt.year
    ra=pearsonr(Su["tmax"],Su["excess"]); rx=pearsonr(Su.loc[~yrs.isin([2020,2021,2022]),"tmax"],Su.loc[~yrs.isin([2020,2021,2022]),"excess"])
    print(f"Spain r all {ra[0]:+.3f} (p={ra[1]:.1e}) | excl 2020-22 {rx[0]:+.3f} (p={rx[1]:.1e})")
except Exception as e:
    print("[spain sensitivity skipped:", repr(e), "]")

# ----------------------------------------------------------------------------
# Phase 7 — consolidated summary
# ----------------------------------------------------------------------------
summary = pd.DataFrame([
    {"metric":"panel_rows","value":panel.shape[0]},
    {"metric":"model_rows","value":len(M)},
    {"metric":"health_red_positives","value":int(M['health_red'].sum())},
    {"metric":"health_tail_xi","value":round(xi_h,3)},
    {"metric":"grid_tail_xi","value":round(xi_g,3)},
    {"metric":"independence_tau","value":round(tau,3)},
    {"metric":"floor_AUPRC_L1","value":round(floor[1],3)},
    {"metric":"floor_AUPRC_L3","value":round(floor[3],3)},
    {"metric":"floor_AUPRC_L7","value":round(floor[7],3)},
    {"metric":"tsfm_D_L7","value":round(fair[7][1],3) if fair else None},
    {"metric":"tsfm_A_L7","value":round(fair[7][0],3) if fair else None},
    {"metric":"shap_heat_share_health_pct","value":round(share,1)},
    {"metric":"shap_heat_share_grid_pct","value":round(share_g,1)},
    {"metric":"N12_dNB_L7","value":round(alerts[7][0],4)},
    {"metric":"N12_dNB_L7_ci_lo","value":round(alerts[7][1],4)},
    {"metric":"N12_dNB_L7_ci_hi","value":round(alerts[7][2],4)},
])
# equity (from the committed decile file; Phase 6 needs a live ONS fetch not run offline)
try:
    eq = pd.read_csv(rp("phase6_equity_by_decile.csv")).dropna(subset=["decile","heat_slope"])
    if len(eq) >= 3:
        erho, ep = spearmanr(eq["decile"], eq["heat_slope"])
        summary = pd.concat([summary, pd.DataFrame([
            {"metric":"equity_decile_rho","value":round(float(erho),3)},
            {"metric":"equity_decile_p","value":round(float(ep),3)},
            {"metric":"equity_n_deciles","value":int(len(eq))}])], ignore_index=True)
except Exception as e:
    print("[equity summary rows skipped:", repr(e), "]")
savecsv(summary, "f4_results_summary.csv")

print("\n--- RESULT CHECKS ---")
checks=[("independence |tau|<0.2",abs(tau)<0.2),
        ("health tail heavier than grid",xi_h>xi_g),
        ("SHAP health more heat-driven than grid",share>share_g),
        ("temperature drives health >50%",share>50),
        ("model beats temp-rule at L7 (CI>0)",alerts[7][1]>0)]
for nm,ok in checks: print(("  PASS " if ok else "  FAIL ")+nm)

print("\nGB regeneration complete.")
