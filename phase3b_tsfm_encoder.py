"""
F4 — Phase 3b: pretrained-TSFM SHARED ENCODER (N6, the headline)

One frozen time-series foundation model embeds the shared climate-driver history window;
TWO light heads read that SAME embedding -> health-red probability + grid demand.
That shared representation IS the coupling mechanism (health & grid occurrences are
near-independent, so the value is a shared encoder, not co-occurrence).

Embedder backends (pluggable):
  - "chronos" : amazon Chronos-Bolt .embed(), frozen, mean-pooled  (real TSFM; needs >=3GB RAM)
  - "timesfm" : Kaggle GPU — TimesFM 2.5 zero-shot forecast features (see timesfm skill)
  - "randproj": cheap deterministic random projection — LOCAL PLUMBING TEST ONLY (not science)

Resource guard: a real TSFM is refused when RAM < 3 GB (this box has ~0.7 GB free) so we
never thrash the machine — run it on Kaggle (Internet+GPU). Locally we validate the whole
shared-encoder pipeline end-to-end with the randproj stand-in.

Evaluated with the Phase-3a rolling-origin CV so numbers are comparable to the baseline floor.
Output: data/phase3b_encoder.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, r2_score, mean_squared_error

from phase0_data_audit import DATA_DIR

CONTEXT = 28            # days of climate history fed to the encoder
DRIVERS = ["cet_max", "cet_mean"]
LEADS = (1, 3, 7)

# ---------------------------------------------------------------- embedders
def ram_gb():
    try:
        import psutil; return psutil.virtual_memory().available / 1e9
    except Exception:
        return 99.0

def make_embedder(backend="randproj", dim=16):
    if backend == "randproj":                       # numpy-only plumbing test
        rng = np.random.default_rng(0)
        W = rng.standard_normal((dim, CONTEXT * len(DRIVERS)))
        def emb(win):                               # win: (CONTEXT, n_drivers)
            return np.tanh(W @ (win.flatten() / (np.std(win) + 1e-6)))
        return emb, dim
    if backend == "chronos":
        if ram_gb() < 3.0:
            raise MemoryError(f"Only {ram_gb():.1f} GB free — run Chronos on Kaggle (>=3GB/GPU).")
        import torch
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
        def emb(win):                               # embed each driver, concat mean-pooled
            vecs = []
            for j in range(win.shape[1]):
                e, _ = pipe.embed(torch.tensor(win[:, j], dtype=torch.float32))
                vecs.append(e.mean(dim=1).squeeze().detach().cpu().numpy())
            return np.concatenate(vecs)
        return emb, None
    if backend == "timesfm":
        # Kaggle GPU path — zero-shot forecast of the target series as features.
        # See timesfm-forecasting skill: TimesFM_2p5_200M_torch.from_pretrained(...).forecast(...)
        raise NotImplementedError("Run the timesfm backend on Kaggle GPU (see README).")
    raise ValueError(backend)

# ------------------------------------------------------------ shared encoder
def build_embeddings(p, embed):
    """For each day with a full CONTEXT window, produce the shared embedding."""
    p = p.sort_values("date").reset_index(drop=True)
    drv = p[DRIVERS].ffill().bfill().values
    rows, idx = [], []
    for t in range(CONTEXT, len(p)):
        win = drv[t - CONTEXT:t, :]
        if np.isnan(win).any():
            continue
        rows.append(embed(win)); idx.append(t)
    E = pd.DataFrame(rows, index=idx).add_prefix("z")
    out = p.loc[idx, ["date", "health_red", "nd_peak"]].reset_index(drop=True)
    return pd.concat([out, E.reset_index(drop=True)], axis=1)

def eval_shared(enc, n_splits=5, embargo=7):
    zcols = [c for c in enc.columns if c.startswith("z")]
    res = {}
    for lead in LEADS:
        d = enc.copy()
        d["y_health"] = d["health_red"].shift(-lead)
        d["y_grid"] = d["nd_peak"].shift(-lead)
        d = d.dropna(subset=["y_health", "y_grid"]).reset_index(drop=True)
        tss = TimeSeriesSplit(n_splits=n_splits, gap=embargo)
        yh, ph, yg, pg = [], [], [], []
        for tr, te in tss.split(d):
            a, b = d.iloc[tr], d.iloc[te]
            if a["y_health"].nunique() < 2:
                continue
            hh = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, C=0.5))])
            hh.fit(a[zcols], a["y_health"]); ph.extend(hh.predict_proba(b[zcols])[:, 1]); yh.extend(b["y_health"])
            gg = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=5.0))])
            gg.fit(a[zcols], a["y_grid"]); pg.extend(gg.predict(b[zcols])); yg.extend(b["y_grid"])
        yh, ph, yg, pg = map(np.array, (yh, ph, yg, pg))
        ap = average_precision_score(yh, ph) if len(yh) and yh.sum() >= 2 else np.nan
        res[lead] = dict(n=len(yh), health_AUPRC=ap, grid_R2=r2_score(yg, pg) if len(yg) else np.nan)
    return res

def main(backend=None):
    p = pd.read_csv(os.path.join(DATA_DIR, "f4_model_table.csv"), parse_dates=["date"])
    p = p[p["date"].dt.month.isin([6, 7, 8, 9])].reset_index(drop=True)

    if backend is None:
        backend = "chronos" if ram_gb() >= 3.0 else "randproj"
    print(f"Available RAM {ram_gb():.1f} GB -> embedder backend = '{backend}'")
    try:
        embed, _ = make_embedder(backend)
    except MemoryError as e:
        print(f"[guard] {e}\n[guard] falling back to 'randproj' plumbing test locally.")
        backend = "randproj"; embed, _ = make_embedder(backend)

    enc = build_embeddings(p, embed)
    res = eval_shared(enc)

    print(f"\n=== SHARED-ENCODER ({backend}) — rolling-origin CV ===")
    if backend == "randproj":
        print("NOTE: randproj is a PLUMBING test (random embedding), NOT a scientific result.")
        print("      The real N6 result comes from backend='chronos'/'timesfm' on Kaggle.\n")
    rows = []
    for lead, r in res.items():
        print(f"  L={lead}d  n={r['n']}  health_AUPRC={r['health_AUPRC']:.3f}  grid_R2={r['grid_R2']:+.3f}")
        rows.append(dict(backend=backend, lead=lead, **r))
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "phase3b_encoder.csv"), index=False)
    print("\nSaved phase3b_encoder.csv")
    print("Compare health_AUPRC to the Phase-3a baseline floor (L=1 pooled 0.54).")

if __name__ == "__main__":
    main()
