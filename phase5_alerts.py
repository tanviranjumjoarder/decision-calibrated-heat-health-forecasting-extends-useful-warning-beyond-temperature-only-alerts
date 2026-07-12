"""
F4 — Phase 5: calibrated alerts + beat the temperature-threshold HHA (N3/N5/N8/N12)

Deployable payoff. Under leakage-honest rolling-origin CV:
  - CALIBRATION (N3): calibrated health-red probability (isotonic/sigmoid), report ECE +
    reliability vs the raw model.
  - HHA ANALOGUE vs FULL (N12): the operational alert is temperature-threshold based; we
    compare a temperature-ONLY calibrated alert against the full calibrated model
    (cumulative heat + lead features), especially at longer leads where the temp rule fails.
  - DECISION CURVE / NET BENEFIT (N8): net benefit vs treat-all/treat-none and vs the HHA
    rule at operating thresholds — the deployable readout, not just AUPRC.
  - JOINT ALERT (N5/N3): P(health-red & grid-red)=pi_H*pi_G under independence (tau~=0),
    with an honest tail caveat (only ~1-2 observed compound days).

Outputs: data/phase5_alerts.csv, data/phase5_report.txt, data/phase5_decision_curve.png,
         data/phase5_reliability.png
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss
from phase0_data_audit import DATA_DIR
from phase1_align_split import make_supervised

LEADS = (1, 3, 7)

def feats_of(df):
    lags=[c for c in df.columns if any(c.endswith(f"lag{L}") for L in (1,2,3,7))]
    return lags+[c for c in ["sin_doy","cos_doy","heat_cum3","heat_cum7","heatwave_flag"] if c in df.columns]

def oof_probs(df, feats, target, lead, calibrate=True):
    sup = make_supervised(df, feats, target, lead)
    tss = TimeSeriesSplit(n_splits=5, gap=7); Y=[];P=[];D=[]
    for tr,te in tss.split(sup):
        a,b=sup.iloc[tr],sup.iloc[te]
        yt=a[target].astype(int)
        if yt.nunique()<2: continue
        base=Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),
                       ("m",LogisticRegression(max_iter=2000,C=0.5))])
        # calibrate only when each class has >=3 examples (rare grid_red falls back to raw)
        est=CalibratedClassifierCV(base, method="sigmoid", cv=3) if (calibrate and yt.value_counts().min()>=3) else base
        est.fit(a[feats],yt)
        P+=list(est.predict_proba(b[feats])[:,1]); Y+=list(b[target].astype(int)); D+=list(b["date"])
    return np.array(Y), np.array(P), np.array(D)

def ece(y,p,bins=8):
    edges=np.linspace(0,1,bins+1); e=0
    for i in range(bins):
        m=(p>=edges[i])&(p<edges[i+1])
        if m.sum(): e+=abs(y[m].mean()-p[m].mean())*m.sum()
    return e/len(y)

def net_benefit(y,p,pt):
    pred=p>=pt; N=len(y)
    TP=int((pred&(y==1)).sum()); FP=int((pred&(y==0)).sum())
    return TP/N - FP/N*(pt/(1-pt))

def boot_nb_diff(y,pFull,pHHA,pt,B=3000,seed=0):
    """Bootstrap 95% CI on net-benefit(Full) - net-benefit(HHA) at operating pt."""
    rng=np.random.default_rng(seed); y=np.asarray(y); pF=np.asarray(pFull); pH=np.asarray(pHHA); d=[]
    for _ in range(B):
        i=rng.integers(0,len(y),len(y))
        d.append(net_benefit(y[i],pF[i],pt)-net_benefit(y[i],pH[i],pt))
    return float(np.mean(d)), float(np.percentile(d,2.5)), float(np.percentile(d,97.5))

def main():
    p=pd.read_csv(os.path.join(DATA_DIR,"f4_model_table.csv"),parse_dates=["date"])
    p=p[p["date"].dt.month.isin([6,7,8,9])].reset_index(drop=True)
    feats=feats_of(p); hha_feats=[c for c in feats if c.startswith("cet_max")] or ["heat_cum3"]

    L=[]; rows=[]
    def log(s=""):
        print(s); L.append(s)
    log("================ PHASE 5 — CALIBRATED ALERTS + BEAT-THE-HHA ================")
    log("Full model = all heat+lead features | HHA analogue = temperature-only, both calibrated.\n")

    dc_store={}; rel_store={}
    for lead in LEADS:
        yF,pF,_=oof_probs(p,feats,"health_red",lead,calibrate=True)
        yH,pH,_=oof_probs(p,hha_feats,"health_red",lead,calibrate=True)
        base=yF.mean()
        apF=average_precision_score(yF,pF) if yF.sum()>=2 else np.nan
        apH=average_precision_score(yH,pH) if yH.sum()>=2 else np.nan
        eF,eH=ece(yF,pF),ece(yH,pH); brF=brier_score_loss(yF,pF)
        # net benefit across operating thresholds
        grid=np.round(np.linspace(0.05,0.40,8),3)
        nbF=[net_benefit(yF,pF,t) for t in grid]; nbH=[net_benefit(yH,pH,t) for t in grid]
        nbAll=[base-(1-base)*(t/(1-t)) for t in grid]
        dc_store[lead]=(grid,nbF,nbH,nbAll); rel_store[lead]=(yF,pF)
        # headline net benefit at pt = base rate (a reasonable operating point)
        pt=round(float(base),3); pt=min(max(pt,0.06),0.35)
        nbF_pt=net_benefit(yF,pF,pt); nbH_pt=net_benefit(yH,pH,pt)
        dmean,dlo,dhi=boot_nb_diff(yF,pF,pH,pt)      # CI on Full - HHA net benefit
        sig="**significant**" if dlo>0 else ("HHA better" if dhi<0 else "CI spans 0")
        log(f"L={lead}d  base={base:.3f}  AUPRC full={apF:.3f} vs HHA={apH:.3f}  "
            f"ECE full={eF:.3f} HHA={eH:.3f}")
        log(f"        net-benefit @pt={pt}:  FULL={nbF_pt:+.4f}  HHA(temp-only)={nbH_pt:+.4f}  "
            f"treat-all={base-(1-base)*(pt/(1-pt)):+.4f}")
        log(f"        ΔNB (Full-HHA) = {dmean:+.4f}  95% CI [{dlo:+.4f},{dhi:+.4f}]  -> {sig}")
        rows.append(dict(lead=lead,base=base,AUPRC_full=apF,AUPRC_hha=apH,ECE_full=eF,ECE_hha=eH,
                         Brier_full=brF,NB_full=nbF_pt,NB_hha=nbH_pt,dNB=dmean,dNB_lo=dlo,dNB_hi=dhi,pt=pt))

    # joint alert (N5/N3): P(H&G)=piH*piG under independence
    yGr,pGr,_=oof_probs(p,feats,"grid_red",1,calibrate=True) if "grid_red" in p else (np.array([]),np.array([]),None)
    log("")
    if "grid_red" in p and len(pGr):
        yH1,pH1,_=oof_probs(p,feats,"health_red",1,calibrate=True)
        n=min(len(pH1),len(pGr)); joint=pH1[:n]*pGr[:n]
        log(f"JOINT ALERT (N5): P(health-red & grid-red)=piH*piG under independence (tau~0). "
            f"mean={joint.mean():.4f}, max={joint.max():.3f}.")
        log("  Honest caveat: only ~1-2 observed compound days in 2yr -> report as calibrated joint")
        log("  probability with tail-conformal, NOT accuracy; needs long-history/multi-region to verify.")

    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR,"phase5_alerts.csv"),index=False)

    # plots: decision curve (L=7, where temp rule should fail) + reliability (L=1)
    try:
        g,nbF,nbH,nbAll=dc_store[7]
        plt.figure(figsize=(7,4.5))
        plt.plot(g,nbF,"-o",label="Full calibrated model"); plt.plot(g,nbH,"-s",label="HHA (temp-only)")
        plt.plot(g,nbAll,"--",label="Treat-all"); plt.axhline(0,color="k",lw=.8,label="Treat-none")
        plt.xlabel("Threshold probability p_t"); plt.ylabel("Net benefit"); plt.title("Decision curve — health alert, lead 7d (N8/N12)")
        plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"phase5_decision_curve.png"),dpi=130); plt.close()
        yF,pF=rel_store[1]
        bins=np.linspace(0,1,9); idx=np.digitize(pF,bins)-1
        xs=[pF[idx==i].mean() for i in range(8) if (idx==i).sum()]; ys=[yF[idx==i].mean() for i in range(8) if (idx==i).sum()]
        plt.figure(figsize=(5,5)); plt.plot([0,1],[0,1],"k--",lw=.8); plt.plot(xs,ys,"-o")
        plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency"); plt.title(f"Reliability — calibrated health alert, lead 1d (ECE={ece(yF,pF):.3f})")
        plt.tight_layout(); plt.savefig(os.path.join(DATA_DIR,"phase5_reliability.png"),dpi=130); plt.close()
        log("\nSaved plots: phase5_decision_curve.png, phase5_reliability.png")
    except Exception as e:
        log(f"[plot skipped: {e}]")

    with open(os.path.join(DATA_DIR,"phase5_report.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(L))
    log("Saved: phase5_alerts.csv, phase5_report.txt")

if __name__ == "__main__":
    main()
