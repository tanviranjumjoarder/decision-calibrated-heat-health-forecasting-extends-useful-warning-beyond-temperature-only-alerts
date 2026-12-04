"""Shared, strictly prospective evaluation protocol for the revision (SFTR-D-26-05615).

Everything that is used to make a historical forecast is derived from information
available at the forecast origin of that fold:

  * red-day threshold  -> 90th percentile of the warm-season ED excess observed
                          strictly before the fold's first test origin
  * imputation/scaling -> fitted on the fold's training rows only
  * model coefficients -> fitted on the fold's training rows only
  * hyperparameters    -> (tuned models) inner time-ordered CV on training rows only
  * Platt calibration  -> (pre-specified, as submitted) sigmoid map fitted by 3-fold
                          internal cross-validation on the fold's training rows only;
                          a time-ordered variant (earliest 70 % fit / latest 30 %
                          calibrate) and isotonic/no calibration are sensitivity analyses
  * decision threshold -> fixed a priori at p_t = 0.10 (the design base rate of a
                          top-decile event); never read from the test set

Training pairs (t -> t+L) are kept only if the label date t+L precedes the first test
origin, so no training label is observed after the forecast is issued.
"""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "results_revision")
os.makedirs(OUT, exist_ok=True)
WARM = [6, 7, 8, 9]
LEADS = (1, 3, 7)
PT = 0.10  # a-priori decision threshold


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    print("  csv:", name)


# ---------------------------------------------------------------------------
# data + features (identical construction to the original submission)
# ---------------------------------------------------------------------------
def load_panel():
    panel = pd.read_csv(os.path.join(RES, "f4_daily_panel.csv"), parse_dates=["date"])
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
    # autoregressive benchmark: excess known with a conservative 2-day reporting delay
    for L in (2, 3, 7): p[f"exc_lag{L}"] = p["ed_excess"].shift(L)
    p["grid_sev"] = -p["grid_surplus"]
    for L in (1, 2): p[f"surplus_lag{L}"] = p["grid_surplus"].shift(L)
    return panel, p


panel, P = load_panel()
PW = P[P["date"].dt.month.isin(WARM)].reset_index(drop=True)
M = PW.dropna(subset=["ed_excess"]).reset_index(drop=True)

FEATS = [c for c in M.columns if any(c.endswith(f"lag{L}") for L in (1, 2, 3, 7))
         and c.split("_lag")[0] in ("cet_max", "cet_mean", "heat_deg")] + \
        ["sin_doy", "cos_doy", "heat_cum3", "heat_cum7", "heatwave_flag"]
TMAX_LAGS = [f"cet_max_lag{L}" for L in (1, 2, 3, 7)]
TEMP_STRONG = [c for c in FEATS if c not in ("sin_doy", "cos_doy")]
CUMHEAT = TMAX_LAGS + ["heat_cum3", "heat_cum7", "heatwave_flag"]
AR = ["exc_lag2", "exc_lag3", "exc_lag7"]
SETS = {"full": FEATS, "tmax_lags": TMAX_LAGS, "temp_strong": TEMP_STRONG,
        "tmax_cumheat": CUMHEAT, "ar_only": AR + ["sin_doy", "cos_doy"], "full_ar": FEATS + AR}


def make_sup(df, feats, lead, target="ed_excess", date_col="date", step_days=1):
    """Calendar-contiguous supervised pairs (t -> t+lead)."""
    cols = list(dict.fromkeys([date_col] + feats))
    d = df[cols].copy()
    d["y_val"] = df[target].shift(-lead)
    d["y_date"] = df[date_col].shift(-lead)
    keep = (d["y_date"] - df[date_col]).dt.days == lead*step_days
    return d[keep].dropna(subset=["y_val"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# folds
# ---------------------------------------------------------------------------
def folds_rolling(d, k=5, gap=7):
    return list(TimeSeriesSplit(k, gap=gap).split(d))


def folds_season(d, date_col="date"):
    yrs = d[date_col].dt.year.values; out = []
    for y in sorted(set(yrs))[1:]:
        out.append((np.where(yrs < y)[0], np.where(yrs == y)[0]))
    return out


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
def logit(p_):
    p_ = np.clip(p_, 1e-6, 1-1e-6); return np.log(p_/(1-p_))


def base_logistic(C=0.5):
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                     ("m", LogisticRegression(max_iter=5000, C=C))])


def platt_temporal(make_est, Xa, ya, Xb, frac=0.7):
    """Time-ordered Platt scaling inside the training fold. Returns (p_test, used_flag)."""
    n = len(ya); cut = int(np.floor(frac*n))
    ya = np.asarray(ya); ok = (ya[:cut].sum() >= 2 and (cut - ya[:cut].sum()) >= 2
                               and ya[cut:].sum() >= 1 and (n-cut-ya[cut:].sum()) >= 1)
    full = make_est().fit(Xa, ya)
    raw_b = full.predict_proba(Xb)[:, 1]
    if not ok:
        return raw_b, False
    inner = make_est().fit(Xa.iloc[:cut], ya[:cut])
    s_cal = logit(inner.predict_proba(Xa.iloc[cut:])[:, 1]).reshape(-1, 1)
    pl = LogisticRegression(C=1e6, max_iter=5000).fit(s_cal, ya[cut:])
    return pl.predict_proba(logit(raw_b).reshape(-1, 1))[:, 1], True


def platt_cv3(make_est, Xa, ya, Xb):
    """Original submission's calibration (stratified 3-fold sigmoid inside the training fold)."""
    from sklearn.calibration import CalibratedClassifierCV
    ya = np.asarray(ya)
    if min(ya.sum(), len(ya)-ya.sum()) < 3:
        return make_est().fit(Xa, ya).predict_proba(Xb)[:, 1], False
    est = CalibratedClassifierCV(make_est(), method="sigmoid", cv=3).fit(Xa, ya)
    return est.predict_proba(Xb)[:, 1], True


def isotonic_temporal(make_est, Xa, ya, Xb, frac=0.7):
    from sklearn.isotonic import IsotonicRegression
    n = len(ya); cut = int(np.floor(frac*n)); ya = np.asarray(ya)
    full = make_est().fit(Xa, ya); raw_b = full.predict_proba(Xb)[:, 1]
    if ya[:cut].sum() < 2 or ya[cut:].sum() < 1:
        return raw_b, False
    inner = make_est().fit(Xa.iloc[:cut], ya[:cut])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner.predict_proba(Xa.iloc[cut:])[:, 1], ya[cut:])
    return iso.predict(raw_b), True


# ---------------------------------------------------------------------------
# the prospective out-of-fold engine
# ---------------------------------------------------------------------------
def prospective_oof(df, feats, lead, make_est=lambda: base_logistic(0.5), calib="platt_cv3",
                    q=0.90, k=5, gap=7, fold_mode="rolling", threshold_mode="expanding",
                    target="ed_excess", date_col="date", step_days=1, min_train_pos=2,
                    fixed_thr=None, hist=None, return_meta=False):
    """Pooled out-of-fold predictions with every quantity fixed at the fold origin.

    threshold_mode: 'expanding' -> q-quantile of `target` over warm-season history strictly
                    before the first test origin (prospective; primary);
                    'full' -> the original single full-sample quantile (retrospective, for
                    comparison only); 'fixed' -> use fixed_thr.
    hist: DataFrame with [date_col, target] used to compute the expanding threshold
          (defaults to df).
    """
    d = make_sup(df, feats, lead, target=target, date_col=date_col, step_days=step_days)
    hist = df if hist is None else hist
    full_thr = df[target].quantile(q)
    sp = folds_rolling(d, k, gap) if fold_mode == "rolling" else folds_season(d, date_col)
    Y, Pp, F, D, meta = [], [], [], [], []
    for fi, (a_i, b_i) in enumerate(sp):
        b = d.iloc[b_i]
        origin = b[date_col].min()
        a = d.iloc[a_i]
        a = a[a["y_date"] < origin]  # every training label observed before the origin
        if threshold_mode == "expanding":
            h = hist.loc[hist[date_col] < origin, target].dropna()
            thr = h.quantile(q) if len(h) >= 10 else np.nan
        elif threshold_mode == "full":
            thr = full_thr
        else:
            thr = fixed_thr
        if not np.isfinite(thr):
            meta.append(dict(fold=fi, origin=origin.date(), n_train=len(a), thr=np.nan, skipped="history<10")); continue
        ya = (a["y_val"] >= thr).astype(int).values
        yb = (b["y_val"] >= thr).astype(int).values
        row = dict(fold=fi, origin=origin.date(), train_from=a[date_col].min().date() if len(a) else None,
                   train_to=a[date_col].max().date() if len(a) else None, test_to=b[date_col].max().date(),
                   n_train=len(a), n_test=len(b), thr=round(float(thr), 3),
                   train_pos=int(ya.sum()), test_pos=int(yb.sum()))
        if ya.sum() < min_train_pos or len(np.unique(ya)) < 2:
            row["skipped"] = "too few training events"; meta.append(row); continue
        Xa, Xb = a[feats], b[feats]
        if calib == "platt_temporal":
            pb, used = platt_temporal(make_est, Xa, ya, Xb)
        elif calib == "platt_cv3":
            pb, used = platt_cv3(make_est, Xa, ya, Xb)
        elif calib == "isotonic_temporal":
            pb, used = isotonic_temporal(make_est, Xa, ya, Xb)
        else:
            pb, used = make_est().fit(Xa, ya).predict_proba(Xb)[:, 1], False
        row["calibrated"] = used; row["train_base_rate"] = round(float(ya.mean()), 3)
        meta.append(row)
        Y += list(yb); Pp += list(pb); F += [fi]*len(b); D += list(b[date_col])
    out = (np.array(Y), np.array(Pp), np.array(F), np.array(D))
    return (out + (pd.DataFrame(meta),)) if return_meta else out


# ---------------------------------------------------------------------------
# metrics + bootstraps
# ---------------------------------------------------------------------------
def nb(y, p_, pt=PT):
    pred = p_ >= pt; n = len(y)
    return (pred & (y == 1)).sum()/n - (pred & (y == 0)).sum()/n*(pt/(1-pt))


def nb_rule(y, alert, pt=PT):
    alert = np.asarray(alert).astype(bool); n = len(y)
    return (alert & (y == 1)).sum()/n - (alert & (y == 0)).sum()/n*(pt/(1-pt))


def ece(y, p_, bins=8):
    ed = np.linspace(0, 1, bins+1); e = 0
    for i in range(bins):
        m = (p_ >= ed[i]) & (p_ < ed[i+1]) if i < bins-1 else (p_ >= ed[i]) & (p_ <= ed[i+1])
        if m.sum(): e += abs(y[m].mean()-p_[m].mean())*m.sum()
    return e/len(y)


def cal_slope_int(y, p_):
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(logit(p_).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def ap(y, p_):
    return average_precision_score(y, p_) if (y.sum() >= 1 and len(np.unique(y)) > 1) else np.nan


def boot_idx(n, B=2000, block=None, seed=SEED):
    rng = np.random.default_rng(seed)
    for _ in range(B):
        if block:
            st = rng.integers(0, n, int(np.ceil(n/block)))
            yield np.concatenate([np.arange(s, s+block) % n for s in st])[:n]
        else:
            yield rng.integers(0, n, n)


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def boot_stat(fn, n, B=2000, block=None):
    return ci([fn(i) for i in boot_idx(n, B, block)])


def summarise(y, p_, pt=PT, B=2000):
    lo, hi = boot_stat(lambda i: ap(y[i], p_[i]), len(y), B)
    blo, bhi = boot_stat(lambda i: ap(y[i], p_[i]), len(y), B, block=14)
    slope, inter = cal_slope_int(y, p_) if len(np.unique(y)) > 1 else (np.nan, np.nan)
    return dict(n=len(y), events=int(y.sum()), base=round(float(y.mean()), 3),
                AUPRC=round(ap(y, p_), 3), AUPRC_lo=round(lo, 3), AUPRC_hi=round(hi, 3),
                AUPRC_blk_lo=round(blo, 3), AUPRC_blk_hi=round(bhi, 3),
                brier=round(brier_score_loss(y, p_), 4), ECE=round(ece(y, p_), 3),
                cal_slope=round(slope, 2), cal_int=round(inter, 2), NB=round(nb(y, p_, pt), 4))


def paired_dnb(yA, pA, dA, yB, pB, dB, pt=PT, B=2000):
    """Net-benefit difference A-B on the common test days (aligned by date)."""
    a = pd.DataFrame({"d": dA, "y": yA, "p": pA}); b = pd.DataFrame({"d": dB, "y2": yB, "q": pB})
    m = a.merge(b, on="d"); assert (m["y"] == m["y2"]).all()
    y, p1, p2 = m["y"].values, m["p"].values, m["q"].values
    obs = nb(y, p1, pt) - nb(y, p2, pt)
    lo, hi = boot_stat(lambda i: nb(y[i], p1[i], pt) - nb(y[i], p2[i], pt), len(y), B)
    blo, bhi = boot_stat(lambda i: nb(y[i], p1[i], pt) - nb(y[i], p2[i], pt), len(y), B, block=14)
    return dict(n=len(y), events=int(y.sum()), dNB=round(obs, 4), lo=round(lo, 4), hi=round(hi, 4),
                blk_lo=round(blo, 4), blk_hi=round(bhi, 4),
                TP_A=int(((p1 >= pt) & (y == 1)).sum()), FP_A=int(((p1 >= pt) & (y == 0)).sum()),
                TP_B=int(((p2 >= pt) & (y == 1)).sum()), FP_B=int(((p2 >= pt) & (y == 0)).sum()))
