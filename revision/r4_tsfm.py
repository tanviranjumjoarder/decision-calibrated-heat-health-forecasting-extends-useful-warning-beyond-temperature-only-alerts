"""Revision analysis 4: sensitivity of the frozen foundation-model result to encoder size,
context length, pooling, embedding compression and use strategy (embedding vs zero-shot
forecast), all under the prospective protocol of common.py.

Strategies
  D  : engineered features + within-fold PCA(k) of the frozen embedding (submitted config D)
  B  : embedding only (PCA k within fold)
  FC : engineered features + Chronos zero-shot median forecast of daily max temperature for
       the target day t+L (and the horizon maximum) -- the 'forecast-the-driver' use of a TSFM

Run: python revision/r4_tsfm.py     (CPU; downloads the public amazon/chronos-bolt-* weights)
"""
import numpy as np, pandas as pd, torch, time
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from chronos import BaseChronosPipeline
from common import *

torch.manual_seed(SEED)
DRV = ["cet_max", "cet_mean"]
cal = P.set_index("date")[DRV].asfreq("D")
dates = list(M["date"])
_pipes = {}


def pipe(size):
    if size not in _pipes:
        _pipes[size] = BaseChronosPipeline.from_pretrained(f"amazon/chronos-bolt-{size}", device_map="cpu",
                                                           torch_dtype=torch.float32)
    return _pipes[size]


def embed(size, ctx, pool):
    """Context = the ctx calendar days strictly before day t (as submitted)."""
    pl = pipe(size); Z = []
    for dv in DRV:
        cs = [torch.tensor(cal.loc[d-pd.Timedelta(days=ctx):d-pd.Timedelta(days=1), dv].values, dtype=torch.float32) for d in dates]
        out = []
        for i in range(0, len(cs), 128):
            em, _ = pl.embed(cs[i:i+128])
            out.append((em.mean(dim=1) if pool == "mean" else em[:, -1, :]).float().numpy())
        Z.append(np.concatenate(out))
    Z = np.concatenate(Z, axis=1)
    return pd.concat([pd.DataFrame({"date": dates}), pd.DataFrame(Z).add_prefix("z")], axis=1)


def forecast_feats(size, ctx):
    """Zero-shot median forecast of daily max temperature from a context ending on day t."""
    pl = pipe(size)
    cs = [torch.tensor(cal.loc[d-pd.Timedelta(days=ctx-1):d, "cet_max"].values, dtype=torch.float32) for d in dates]
    q, mean = pl.predict_quantiles(cs, prediction_length=7, quantile_levels=[0.5])
    med = q[..., 0].numpy()  # (n, 7)
    df = pd.DataFrame({"date": dates})
    for L in LEADS:
        df[f"fc{L}_tmax"] = med[:, L-1]; df[f"fc{L}_hmax"] = med[:, :L].max(axis=1)
    return df


def pca_est(emb_cols, other_cols, k):
    tr = [("e", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("p", PCA(k, random_state=SEED))]), emb_cols)]
    if other_cols:
        tr.append(("o", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), other_cols))
    return lambda: Pipeline([("pre", ColumnTransformer(tr)), ("m", LogisticRegression(max_iter=5000, C=0.5))])


rows = []
ref = {}
for L in LEADS:
    y, p_, _, d_ = prospective_oof(M, FEATS, L, hist=M); ref[L] = (y, p_, d_)
    s = summarise(y, p_, B=1000); s.update(config="A: engineered features (reference)", strategy="A", lead=L); rows.append(s)

CONFIGS = [  # (label, size, ctx, pool, k)
    ("small, 14 d, mean, k=5 (as submitted)", "small", 14, "mean", 5),
    ("tiny, 14 d, mean, k=5", "tiny", 14, "mean", 5),
    ("mini, 14 d, mean, k=5", "mini", 14, "mean", 5),
    ("base, 14 d, mean, k=5", "base", 14, "mean", 5),
    ("small, 28 d, mean, k=5", "small", 28, "mean", 5),
    ("small, 56 d, mean, k=5", "small", 56, "mean", 5),
    ("small, 112 d, mean, k=5", "small", 112, "mean", 5),
    ("small, 14 d, last token, k=5", "small", 14, "last", 5),
    ("small, 14 d, mean, k=2", "small", 14, "mean", 2),
    ("small, 14 d, mean, k=10", "small", 14, "mean", 10),
    ("base, 56 d, mean, k=5", "base", 56, "mean", 5),
]
cache = {}
for label, size, ctx, pool, k in CONFIGS:
    t0 = time.time()
    key = (size, ctx, pool)
    if key not in cache: cache[key] = embed(size, ctx, pool)
    enc = cache[key]; ZC = [c for c in enc.columns if c.startswith("z")]
    ME = M.merge(enc, on="date", how="inner")
    for L in LEADS:
        for strat, cols, fac in (("D", FEATS + ZC, pca_est(ZC, FEATS, k)), ("B", ZC, pca_est(ZC, [], k))):
            y, p_, _, d_ = prospective_oof(ME, cols, L, make_est=fac, hist=M)
            s = summarise(y, p_, B=1000); s.update(config=label, strategy=strat, lead=L)
            if strat == "D":
                r = paired_dnb(y, p_, d_, *ref[L], B=1000)
                s.update(dNB_vs_A=r["dNB"], dNB_lo=r["lo"], dNB_hi=r["hi"])
            rows.append(s)
    print(f"{label}: {time.time()-t0:.0f}s", [(r['lead'], r['strategy'], r['AUPRC']) for r in rows[-6:]])

for size in ("small", "base"):
    fc = forecast_feats(size, 112); MF = M.merge(fc, on="date", how="inner")
    for L in LEADS:
        cols = FEATS + [f"fc{L}_tmax", f"fc{L}_hmax"]
        y, p_, _, d_ = prospective_oof(MF, cols, L, hist=M)
        s = summarise(y, p_, B=1000); s.update(config=f"{size}, 112 d context, zero-shot Tmax forecast", strategy="FC", lead=L)
        r = paired_dnb(y, p_, d_, *ref[L], B=1000); s.update(dNB_vs_A=r["dNB"], dNB_lo=r["lo"], dNB_hi=r["hi"]); rows.append(s)
        # forecast skill of the zero-shot temperature forecast itself (MAE vs observed t+L)
        obs = P.set_index("date")["cet_max"].reindex(fc["date"] + pd.Timedelta(days=L)).values
        s["fc_MAE_degC"] = round(float(np.nanmean(np.abs(fc[f"fc{L}_tmax"].values - obs))), 2)
        pers = P.set_index("date")["cet_max"].reindex(fc["date"]).values
        s["persistence_MAE_degC"] = round(float(np.nanmean(np.abs(pers - obs))), 2)
    print("forecast strategy", size, [(r['lead'], r['AUPRC'], r.get('fc_MAE_degC')) for r in rows[-3:]])

out = pd.DataFrame(rows)
save(out, "R4_tsfm_sensitivity.csv")
print(out[["config", "strategy", "lead", "AUPRC", "AUPRC_lo", "AUPRC_hi", "NB", "dNB_vs_A"]].to_string())
