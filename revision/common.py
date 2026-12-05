"""Shared retrospective temporal evaluation protocol for the revision (SFTR-D-26-05615).

Information set. A forecast with origin t is issued on the morning of day t+1 and uses
  * HadCET daily temperature up to and including day t (provisional values are published the
    next day; later revisions of HadCET are not archived and are a stated limitation);
  * UKHSA emergency-department (ED) outcomes only for days s with s <= t - DELAY, i.e. a
    publication delay of DELAY = 7 days (the dashboard is updated weekly; DELAY = 1 and 14 are
    sensitivity analyses). The UKHSA API serves only the current revision of each series, so
    real-time data vintages cannot be reconstructed; this is a retrospective temporal
    evaluation, not a real-time-vintage backtest.

Everything used to make a historical forecast is fixed at the fold origin:
  * red-day threshold  -> 90th percentile of warm-season ED excess on days s <= origin - DELAY
  * training pairs     -> (t -> t+L) kept only if the outcome date t+L <= origin - DELAY
  * imputation/scaling -> fitted on the fold's training rows only
  * hyperparameters    -> inner rolling-origin CV on training rows only, purged so that every
                          inner training outcome is published before the inner validation origin
  * calibration        -> primary: sigmoid (Platt) map fitted by 3-fold internal CV on the
                          training rows only (as submitted). Sensitivities: a time-ordered split
                          (early rows fit the model, a later purged slice fits the map, and that
                          same fitted model + map score the test rows), isotonic, none
  * decision threshold -> p_t = 0.10, fixed in this revision before re-analysis; never read
                          from the test set

Outer folds are sklearn TimeSeriesSplit(5, gap=7) on supervised rows: the test block starts
7 supervised rows after the last candidate training row, and the outcome-publication rule above
is then applied on dates. Uncertainty uses calendar-aware moving-block bootstraps: blocks of
contiguous dates (14 days for daily GB series, 4 weeks for weekly Spanish series) that never
cross an off-season gap or the end of the record, with each season's sample size preserved.
"""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "results_revision")
os.makedirs(OUT, exist_ok=True)
WARM = [6, 7, 8, 9]
LEADS = (1, 3, 7)
PT = 0.10        # decision threshold of the revision's designated primary analysis
DELAY = 7        # days between an ED outcome date and its availability for training
B_DEFAULT = 2000 # bootstrap replicates for every reported interval (decision-curve bands: 500)
BLOCK_GB = 14    # block length, days
BLOCK_ES = 4     # block length, weeks
CTX = {}         # lead / fold / delay of the fit in progress (read by tuned estimators)
CAL_LOG = []     # one row per calibration fit (events available to fit and calibrate)


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    print("  csv:", name)


# ---------------------------------------------------------------------------
# data + features (identical construction to the original submission)
# ---------------------------------------------------------------------------
def load_panel():
    panel = pd.read_csv(os.path.join(RES, "f4_daily_panel.csv"), parse_dates=["date"])
    p = panel.sort_values("date").reset_index(drop=True)
    return panel, add_features(p)


def add_features(p):
    p = p.copy()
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
    # autoregressive benchmark: excess only once published (lags >= DELAY)
    for L in (DELAY, DELAY+1, DELAY+7): p[f"exc_lag{L}"] = p["ed_excess"].shift(L)
    if "grid_surplus" in p:
        p["grid_sev"] = -p["grid_surplus"]
        for L in (1, 2): p[f"surplus_lag{L}"] = p["grid_surplus"].shift(L)
    return p


panel, P = load_panel()
PW = P[P["date"].dt.month.isin(WARM)].reset_index(drop=True)
M = PW.dropna(subset=["ed_excess"]).reset_index(drop=True)

FEATS = [c for c in M.columns if any(c.endswith(f"lag{L}") for L in (1, 2, 3, 7))
         and c.split("_lag")[0] in ("cet_max", "cet_mean", "heat_deg")] + \
        ["sin_doy", "cos_doy", "heat_cum3", "heat_cum7", "heatwave_flag"]
TMAX_LAGS = [f"cet_max_lag{L}" for L in (1, 2, 3, 7)]
TEMP_STRONG = [c for c in FEATS if c not in ("sin_doy", "cos_doy")]
CUMHEAT = TMAX_LAGS + ["heat_cum3", "heat_cum7", "heatwave_flag"]
SEASON = ["sin_doy", "cos_doy"]
AR = [f"exc_lag{L}" for L in (DELAY, DELAY+1, DELAY+7)]
SETS = {"full": FEATS, "tmax_lags": TMAX_LAGS, "temp_strong": TEMP_STRONG,
        "tmax_cumheat": CUMHEAT, "ar_only": AR + SEASON, "full_ar": FEATS + AR}
# fixed climatological reference for temperature splines (no study-period information)
CLIM_REF = P[(P.date.dt.year.between(1991, 2020)) & P.date.dt.month.isin(WARM)]["cet_max"]


def make_sup(df, feats, lead, target="ed_excess", date_col="date", step_days=1):
    """Calendar-contiguous supervised pairs (origin t -> target t+lead); origin and target both
    lie in the rows of df (for GB: both in the warm season)."""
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


def purged_time_splits(origin_dates, n_splits, lead=None, delay=None, step_days=1):
    """Rolling-origin inner splits in which every training outcome (origin + lead) is published
    (outcome date <= validation origin - delay) before the first validation origin."""
    lead = CTX.get("lead", 1) if lead is None else lead
    delay = CTX.get("delay", DELAY) if delay is None else delay
    step = CTX.get("step_days", step_days)
    od = pd.DatetimeIndex(origin_dates)
    out = []
    for tr, va in TimeSeriesSplit(n_splits).split(np.arange(len(od))):
        v0 = od[va].min()
        keep = tr[(od[tr] + pd.Timedelta(days=lead*step)) <= v0 - pd.Timedelta(days=delay)]
        out.append((keep, va))
    return out


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
def logit(p_):
    p_ = np.clip(p_, 1e-6, 1-1e-6); return np.log(p_/(1-p_))


def base_logistic(C=0.5):
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                     ("m", LogisticRegression(max_iter=5000, C=C))])


def _temporal_parts(Xa, ya, frac):
    """Early rows fit the model, a later slice calibrates it; fitting outcomes must be published
    before the first calibration origin (purge of lead + DELAY)."""
    od = pd.DatetimeIndex(Xa.index); n = len(ya); cut = int(np.floor(frac*n))
    lead, delay, step = CTX.get("lead", 1), CTX.get("delay", DELAY), CTX.get("step_days", 1)
    c0 = od[cut]
    fit_i = np.where((od[:cut] + pd.Timedelta(days=lead*step)) <= c0 - pd.Timedelta(days=delay))[0]
    cal_i = np.arange(cut, n)
    return fit_i, cal_i


def _log_cal(method, ya, fit_i, cal_i, used):
    CAL_LOG.append(dict(method=method, lead=CTX.get("lead"), fold=CTX.get("fold"), tag=CTX.get("tag", ""),
                        n_fit=len(fit_i), events_fit=int(ya[fit_i].sum()), n_cal=len(cal_i),
                        events_cal=int(ya[cal_i].sum()), calibrated=used))


def platt_temporal(make_est, Xa, ya, Xb, frac=0.7):
    """Time-ordered Platt scaling: the model fitted on the early rows is the model that is
    calibrated on the later slice and then applied to the test rows (no refit)."""
    ya = np.asarray(ya); fit_i, cal_i = _temporal_parts(Xa, ya, frac)
    ok = (ya[fit_i].sum() >= 2 and (len(fit_i)-ya[fit_i].sum()) >= 2 and ya[cal_i].sum() >= 1
          and (len(cal_i)-ya[cal_i].sum()) >= 1)
    _log_cal("platt_temporal", ya, fit_i, cal_i, ok)
    if not ok:  # fallback, logged: uncalibrated model on all training rows
        return make_est().fit(Xa, ya).predict_proba(Xb)[:, 1], False
    inner = make_est().fit(Xa.iloc[fit_i], ya[fit_i])
    s_cal = logit(inner.predict_proba(Xa.iloc[cal_i])[:, 1]).reshape(-1, 1)
    pl = LogisticRegression(C=1e6, max_iter=5000).fit(s_cal, ya[cal_i])
    return pl.predict_proba(logit(inner.predict_proba(Xb)[:, 1]).reshape(-1, 1))[:, 1], True


def isotonic_temporal(make_est, Xa, ya, Xb, frac=0.7):
    from sklearn.isotonic import IsotonicRegression
    ya = np.asarray(ya); fit_i, cal_i = _temporal_parts(Xa, ya, frac)
    ok = ya[fit_i].sum() >= 2 and ya[cal_i].sum() >= 1 and len(np.unique(ya[fit_i])) > 1
    _log_cal("isotonic_temporal", ya, fit_i, cal_i, ok)
    if not ok:
        return make_est().fit(Xa, ya).predict_proba(Xb)[:, 1], False
    inner = make_est().fit(Xa.iloc[fit_i], ya[fit_i])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner.predict_proba(Xa.iloc[cal_i])[:, 1], ya[cal_i])
    return iso.predict(inner.predict_proba(Xb)[:, 1]), True


def platt_cv3(make_est, Xa, ya, Xb):
    """Primary calibration (as submitted): sigmoid map, stratified 3-fold CV inside the training
    rows; the three calibrated sub-models are averaged. Test outcomes are never used."""
    from sklearn.calibration import CalibratedClassifierCV
    ya = np.asarray(ya)
    if min(ya.sum(), len(ya)-ya.sum()) < 3:
        _log_cal("platt_cv3", ya, np.arange(len(ya)), np.arange(0), False)
        return make_est().fit(Xa, ya).predict_proba(Xb)[:, 1], False
    est = CalibratedClassifierCV(make_est(), method="sigmoid", cv=3).fit(Xa, ya)
    _log_cal("platt_cv3", ya, np.arange(len(ya)), np.arange(len(ya)), True)
    return est.predict_proba(Xb)[:, 1], True


# ---------------------------------------------------------------------------
# the out-of-fold engine
# ---------------------------------------------------------------------------
def prospective_oof(df, feats, lead, make_est=lambda: base_logistic(0.5), calib="platt_cv3",
                    q=0.90, k=5, gap=7, fold_mode="rolling", threshold_mode="expanding",
                    target="ed_excess", date_col="date", step_days=1, min_train_pos=2,
                    fixed_thr=None, hist=None, return_meta=False, delay=None, tag="", inner_thr=False):
    """Pooled out-of-fold predictions with every quantity fixed at the fold origin.

    threshold_mode: 'expanding' -> q-quantile of `target` over history published by the origin
                    (dates <= origin - delay; primary); 'full' -> the original single
                    full-sample quantile (retrospective, for comparison only); 'fixed'.
    delay: outcome-publication delay in days (default DELAY).
    inner_thr: if True, tuned estimators relabel each inner split with the threshold published by
               that inner validation origin (sensitivity); default False uses the outer fold's c_k.
    """
    delay = DELAY if delay is None else delay
    d = make_sup(df, feats, lead, target=target, date_col=date_col, step_days=step_days)
    hist = df if hist is None else hist
    full_thr = df[target].quantile(q)
    sp = folds_rolling(d, k, gap) if fold_mode == "rolling" else folds_season(d, date_col)
    Y, Pp, F, D, meta = [], [], [], [], []
    for fi, (a_i, b_i) in enumerate(sp):
        b = d.iloc[b_i]
        origin = b[date_col].min()
        avail = origin - pd.Timedelta(days=delay)
        a = d.iloc[a_i]
        a = a[a["y_date"] <= avail]  # every training outcome published by the origin
        h = hist.loc[hist[date_col] <= avail, target].dropna()
        if threshold_mode == "expanding":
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
                   train_to=a[date_col].max().date() if len(a) else None,
                   last_train_outcome=a["y_date"].max().date() if len(a) else None,
                   test_to=b[date_col].max().date(), n_train=len(a), n_test=len(b), thr=round(float(thr), 3),
                   n_hist=int(len(h)), train_pos=int(ya.sum()), test_pos=int(yb.sum()))
        if ya.sum() < min_train_pos or len(np.unique(ya)) < 2:
            row["skipped"] = "too few training events"; meta.append(row); continue
        Xa, Xb = a[feats].copy(), b[feats].copy()
        Xa.index = pd.DatetimeIndex(a[date_col].values); Xb.index = pd.DatetimeIndex(b[date_col].values)
        CTX.update(lead=lead, fold=fi, delay=delay, step_days=step_days, tag=tag, inner_thr=inner_thr, q=q,
                   yval=pd.Series(a["y_val"].values, index=pd.DatetimeIndex(a[date_col].values)),
                   hist=hist.loc[hist[date_col] <= avail, [date_col, target]].dropna().rename(columns={date_col: "date", target: "v"}))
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
    CTX.clear()
    out = (np.array(Y), np.array(Pp), np.array(F), np.array(D))
    return (out + (pd.DataFrame(meta),)) if return_meta else out


# ---------------------------------------------------------------------------
# metrics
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
    """Average precision: the step-wise sum of precision weighted by recall increments
    (sklearn average_precision_score), not a trapezoidal area; reported as AUPRC."""
    return average_precision_score(y, p_) if (y.sum() >= 1 and len(np.unique(y)) > 1) else np.nan


def ll(y, p_):
    return log_loss(y, np.clip(p_, 1e-6, 1-1e-6), labels=[0, 1])


# ---------------------------------------------------------------------------
# calendar-aware bootstrap
# ---------------------------------------------------------------------------
def segments(dates, step_days=1):
    """Index arrays of runs of consecutive dates (a new run starts after any gap > step)."""
    d = pd.DatetimeIndex(dates)
    if len(d) == 0: return []
    assert d.is_monotonic_increasing, "bootstrap needs date-sorted rows"
    gap = np.diff(d.values).astype("timedelta64[D]").astype(int) > step_days
    sid = np.concatenate([[0], np.cumsum(gap)])
    return [np.where(sid == s)[0] for s in np.unique(sid)]


def boot_idx(n, B=B_DEFAULT, block=None, seed=SEED, dates=None, step_days=1):
    """iid (block=None) or calendar-aware moving-block resamples. Blocks are windows of `block`
    consecutive rows inside one run of contiguous dates; they never wrap around or cross an
    off-season gap, and each run keeps its own length."""
    rng = np.random.default_rng(seed)
    segs = segments(dates, step_days) if (block and dates is not None) else [np.arange(n)]
    for _ in range(B):
        if not block:
            yield rng.integers(0, n, n); continue
        parts = []
        for s in segs:
            m = len(s); bl = min(block, m); nb_ = int(np.ceil(m/bl))
            st = rng.integers(0, m-bl+1, nb_)
            parts.append(np.concatenate([s[a:a+bl] for a in st])[:m])
        yield np.concatenate(parts)


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def boot_stat(fn, n, B=B_DEFAULT, block=None, dates=None, step_days=1):
    return ci([fn(i) for i in boot_idx(n, B, block, dates=dates, step_days=step_days)])


def sort_by_date(dates, *arrs):
    o = np.argsort(pd.DatetimeIndex(dates).values, kind="stable")
    return [np.asarray(dates)[o]] + [np.asarray(a)[o] for a in arrs]


def summarise(y, p_, dates, pt=PT, B=B_DEFAULT, block=BLOCK_GB, step_days=1):
    dates, y, p_ = sort_by_date(dates, y, p_)
    lo, hi = boot_stat(lambda i: ap(y[i], p_[i]), len(y), B)
    blo, bhi = boot_stat(lambda i: ap(y[i], p_[i]), len(y), B, block, dates, step_days)
    nlo, nhi = boot_stat(lambda i: nb(y[i], p_[i], pt), len(y), B, block, dates, step_days)
    slope, inter = cal_slope_int(y, p_) if len(np.unique(y)) > 1 else (np.nan, np.nan)
    al = p_ >= pt
    return dict(n=len(y), events=int(y.sum()), base=round(float(y.mean()), 3),
                AUPRC=round(ap(y, p_), 3), AUPRC_lo=round(lo, 3), AUPRC_hi=round(hi, 3),
                AUPRC_blk_lo=round(blo, 3), AUPRC_blk_hi=round(bhi, 3),
                brier=round(brier_score_loss(y, p_), 4), logloss=round(ll(y, p_), 4), ECE=round(ece(y, p_), 3),
                cal_slope=round(slope, 2), cal_int=round(inter, 2), NB=round(nb(y, p_, pt), 4),
                NB_blk_lo=round(nlo, 4), NB_blk_hi=round(nhi, 4),
                alerts=int(al.sum()), TP=int((al & (y == 1)).sum()), FP=int((al & (y == 0)).sum()),
                FN=int((~al & (y == 1)).sum()))


def paired_dnb(yA, pA, dA, yB, pB, dB, pt=PT, B=B_DEFAULT, block=BLOCK_GB, step_days=1):
    """Net-benefit difference A-B on the common test days (aligned by date)."""
    a = pd.DataFrame({"d": dA, "y": yA, "p": pA}); b = pd.DataFrame({"d": dB, "y2": yB, "q": pB})
    m = a.merge(b, on="d").sort_values("d"); assert (m["y"] == m["y2"]).all()
    y, p1, p2, dd = m["y"].values, m["p"].values, m["q"].values, m["d"].values
    obs = nb(y, p1, pt) - nb(y, p2, pt)
    f = lambda i: nb(y[i], p1[i], pt) - nb(y[i], p2[i], pt)
    lo, hi = boot_stat(f, len(y), B)
    blo, bhi = boot_stat(f, len(y), B, block, dd, step_days)
    return dict(n=len(y), events=int(y.sum()), dNB=round(obs, 4), lo=round(lo, 4), hi=round(hi, 4),
                blk_lo=round(blo, 4), blk_hi=round(bhi, 4),
                TP_A=int(((p1 >= pt) & (y == 1)).sum()), FP_A=int(((p1 >= pt) & (y == 0)).sum()),
                TP_B=int(((p2 >= pt) & (y == 1)).sum()), FP_B=int(((p2 >= pt) & (y == 0)).sum()))


def paired_metric(yA, pA, dA, yB, pB, dB, fn, B=B_DEFAULT, block=BLOCK_GB, step_days=1):
    """Generic paired difference fn(A) - fn(B) on common dates with iid and block CIs."""
    a = pd.DataFrame({"d": dA, "y": yA, "p": pA}); b = pd.DataFrame({"d": dB, "y2": yB, "q": pB})
    m = a.merge(b, on="d").sort_values("d"); assert (m["y"] == m["y2"]).all()
    y, p1, p2, dd = m["y"].values, m["p"].values, m["q"].values, m["d"].values
    f = lambda i: fn(y[i], p1[i]) - fn(y[i], p2[i])
    lo, hi = boot_stat(f, len(y), B)
    blo, bhi = boot_stat(f, len(y), B, block, dd, step_days)
    return dict(diff=round(f(np.arange(len(y))), 4), lo=round(lo, 4), hi=round(hi, 4),
                blk_lo=round(blo, 4), blk_hi=round(bhi, 4), n=len(y))


def paired_rule(yA, pA, dA, alert, pt=PT, B=B_DEFAULT, block=BLOCK_GB):
    """NB(model A) - NB(deterministic alert rule) on A's dates (rule aligned to dA)."""
    dA, yA, pA, alert = sort_by_date(dA, yA, pA, np.asarray(alert).astype(bool))
    f = lambda i: nb(yA[i], pA[i], pt) - nb_rule(yA[i], alert[i], pt)
    lo, hi = boot_stat(f, len(yA), B)
    blo, bhi = boot_stat(f, len(yA), B, block, dA)
    return dict(n=len(yA), events=int(yA.sum()), dNB=round(f(np.arange(len(yA))), 4), lo=round(lo, 4),
                hi=round(hi, 4), blk_lo=round(blo, 4), blk_hi=round(bhi, 4),
                TP_A=int(((pA >= pt) & (yA == 1)).sum()), FP_A=int(((pA >= pt) & (yA == 0)).sum()),
                TP_B=int((alert & (yA == 1)).sum()), FP_B=int((alert & (yA == 0)).sum()))
