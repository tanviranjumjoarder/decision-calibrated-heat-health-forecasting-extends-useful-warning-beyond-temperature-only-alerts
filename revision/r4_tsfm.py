"""Revision analysis 4: sensitivity of the frozen foundation-model result to encoder size,
context length, pooling, embedding compression and use strategy (embedding vs zero-shot
forecast), all under the prospective protocol of common.py.

Strategies
  D  : engineered features + within-fold PCA(k) of the frozen embedding (submitted config D)
  B  : embedding only (PCA k within fold)
  FC : engineered features + Chronos zero-shot median forecast of daily max temperature for
       the target day t+L (and the horizon maximum) -- the 'forecast-the-driver' use of a TSFM

Information sets are aligned with the engineered features: the embedding context ends on the
origin day t (engineered cumulative heat includes day t); one configuration repeats the
submitted context that ends on t-1. Every configuration is compared with the engineered model
(A) on identical test days by PAIRED differences in AUPRC and in net benefit (block bootstrap).
Model weights are pinned by Hugging Face commit hash (PINNED below, passed to snapshot_download and verified
after loading); the pins and the loaded snapshots are recorded in R4_model_revisions.csv and the
out-of-fold predictions of every configuration in R4_oof_predictions.csv.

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
# Pinned Hugging Face commit hashes of the weights used for every result in the article. snapshot_download
# resolves exactly this commit (from the local cache or the hub) and the loaded snapshot is checked against it,
# so a rerun cannot silently use different weights.
PINNED = {"tiny": "a0e552de83495b5c28c14c71c374f3e33280b340", "mini": "251268337516a88e253628c43e1d26ec577b376b",
          "small": "772f3d25d38aec6d914c8949dab4462e2d46f5d8", "base": "5d9f166d69f47aef3401367a7b842e78fe97b121"}
_loaded = {}


def pipe(size):
    if size not in _pipes:
        from huggingface_hub import snapshot_download
        local = snapshot_download(f"amazon/chronos-bolt-{size}", revision=PINNED[size])
        got = os.path.basename(os.path.normpath(local))
        if got != PINNED[size]:
            raise RuntimeError(f"chronos-bolt-{size}: resolved snapshot {got} differs from the pinned revision {PINNED[size]}")
        _loaded[size] = got
        _pipes[size] = BaseChronosPipeline.from_pretrained(local, device_map="cpu", torch_dtype=torch.float32)
    return _pipes[size]


def embed(size, ctx, pool, end_offset=0):
    """Context = the ctx calendar days ending on day t - end_offset (0: aligned; 1: as submitted)."""
    pl = pipe(size); Z = []
    for dv in DRV:
        cs = [torch.tensor(cal.loc[d-pd.Timedelta(days=ctx-1+end_offset):d-pd.Timedelta(days=end_offset), dv].values, dtype=torch.float32) for d in dates]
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
    cs = [torch.tensor(cal.loc[d-pd.Timedelta(days=ctx-1):d, "cet_max"].values, dtype=torch.float32) for d in dates]  # ends on day t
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


rows, oof = [], []
ref = {}


def compare(s, y, p_, d_, L):
    r = paired_dnb(y, p_, d_, *ref[L]); a_ = paired_metric(y, p_, d_, *ref[L], ap)
    s.update(dNB_vs_A=r["dNB"], dNB_blk_lo=r["blk_lo"], dNB_blk_hi=r["blk_hi"],
             dAUPRC_vs_A=a_["diff"], dAUPRC_blk_lo=a_["blk_lo"], dAUPRC_blk_hi=a_["blk_hi"])


for L in LEADS:
    y, p_, _, d_ = prospective_oof(M, FEATS, L, hist=M); ref[L] = (y, p_, d_)
    s = summarise(y, p_, d_); s.update(config="A: engineered features (reference)", strategy="A", lead=L); rows.append(s)

CONFIGS = [  # (label, size, ctx, pool, k[, end_offset])
    ("small, 14 d, mean, k=5", "small", 14, "mean", 5),
    ("small, 14 d, mean, k=5, context ends t-1 (as submitted)", "small", 14, "mean", 5, 1),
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
for cfg in CONFIGS:
    label, size, ctx, pool, k = cfg[:5]; off = cfg[5] if len(cfg) > 5 else 0
    t0 = time.time()
    key = (size, ctx, pool, off)
    if key not in cache: cache[key] = embed(size, ctx, pool, off)
    enc = cache[key]; ZC = [c for c in enc.columns if c.startswith("z")]
    ME = M.merge(enc, on="date", how="inner")
    for L in LEADS:
        for strat, cols, fac in (("D", FEATS + ZC, pca_est(ZC, FEATS, k)), ("B", ZC, pca_est(ZC, [], k))):
            y, p_, _, d_ = prospective_oof(ME, cols, L, make_est=fac, hist=M)
            s = summarise(y, p_, d_); s.update(config=label, strategy=strat, lead=L); compare(s, y, p_, d_, L)
            rows.append(s); oof.append(pd.DataFrame({"config": label, "strategy": strat, "lead": L, "date": d_, "y": y, "p": p_}))
    print(f"{label}: {time.time()-t0:.0f}s", [(r['lead'], r['strategy'], r['AUPRC']) for r in rows[-6:]])

for size in ("small", "base"):
    fc = forecast_feats(size, 112); MF = M.merge(fc, on="date", how="inner")
    for L in LEADS:
        cols = FEATS + [f"fc{L}_tmax", f"fc{L}_hmax"]
        y, p_, _, d_ = prospective_oof(MF, cols, L, hist=M)
        lab = f"{size}, 112 d context, zero-shot Tmax forecast"
        s = summarise(y, p_, d_); s.update(config=lab, strategy="FC", lead=L); compare(s, y, p_, d_, L); rows.append(s)
        oof.append(pd.DataFrame({"config": lab, "strategy": "FC", "lead": L, "date": d_, "y": y, "p": p_}))
        # forecast skill of the zero-shot temperature forecast itself (MAE vs observed t+L)
        obs = P.set_index("date")["cet_max"].reindex(fc["date"] + pd.Timedelta(days=L)).values
        s["fc_MAE_degC"] = round(float(np.nanmean(np.abs(fc[f"fc{L}_tmax"].values - obs))), 2)
        pers = P.set_index("date")["cet_max"].reindex(fc["date"]).values
        s["persistence_MAE_degC"] = round(float(np.nanmean(np.abs(pers - obs))), 2)
    print("forecast strategy", size, [(r['lead'], r['AUPRC'], r.get('fc_MAE_degC')) for r in rows[-3:]])

out = pd.DataFrame(rows)
save(out, "R4_tsfm_sensitivity.csv"); save(pd.concat(oof), "R4_oof_predictions.csv")
rev = [dict(model=f"amazon/chronos-bolt-{sz}", revision=PINNED[sz], loaded_snapshot=_loaded.get(sz, ""),
            verified=_loaded.get(sz) == PINNED[sz]) for sz in ("tiny", "mini", "small", "base")]
save(pd.DataFrame(rev), "R4_model_revisions.csv")
fam = out[out.strategy.isin(["D", "B", "FC"])]
print("configurations x leads:", fam.groupby("strategy").size().to_dict())
print("paired AUPRC gain, block CI above 0:", int((fam.dAUPRC_blk_lo > 0).sum()), "| paired NB gain above 0:", int((fam.dNB_blk_lo > 0).sum()),
      "| paired NB loss below 0:", int((fam.dNB_blk_hi < 0).sum()))
print(out[["config", "strategy", "lead", "AUPRC", "NB", "dAUPRC_vs_A", "dAUPRC_blk_lo", "dAUPRC_blk_hi", "dNB_vs_A", "dNB_blk_lo", "dNB_blk_hi"]].to_string())
