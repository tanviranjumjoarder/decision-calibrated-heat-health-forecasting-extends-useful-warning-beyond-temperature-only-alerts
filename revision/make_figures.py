"""Regenerate every manuscript figure for the revision in one consistent style.

Style: Arial, 7-9 pt at final printed size, Elsevier column widths (90 / 140 / 190 mm),
600 dpi, Okabe-Ito colour-blind-safe palette, fixed colour per model across all figures,
bold panel labels (a), (b), ...

Run (after r1-r7): python revision/make_figures.py  -> figures_revision/*.png
"""
import os, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from scipy.stats import norm
from common import M, P, FEATS, OUT as RR, RES, ROOT, nb, boot_stat, WARM

FIG = os.path.join(ROOT, "figures_revision"); os.makedirs(FIG, exist_ok=True)
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42, "axes.titlepad": 4})
MM = 1/25.4; W1, W15, W2 = 90*MM, 140*MM, 190*MM
BLUE, VERM, ORANGE, PURPLE, GREEN, SKY, YELLOW = "#0072B2", "#D55E00", "#E69F00", "#CC79A7", "#009E73", "#56B4E9", "#F0E442"
GREY, LGREY, BROWN, BLACK = "#4D4D4D", "#BDBDBD", "#8C510A", "#000000"
COL = {"Proposed (full, C=0.5)": BLUE, "Temp-only: lagged Tmax": VERM, "Temp-only: Tmax + cumulative heat": ORANGE,
       "Temp-only: all temperature features": PURPLE, "Seasonality only (sin/cos day-of-year)": GREEN,
       "Gradient boosting, tuned": SKY, "GAM-style spline logistic": GREY, "DLNM-style cross-basis": "#999999",
       "Autoregressive (lagged ED excess)": BROWN}
LAB = {"Proposed (full, C=0.5)": "Proposed (temperature + calendar)", "Temp-only: lagged Tmax": "Lagged Tmax (as submitted)",
       "Temp-only: Tmax + cumulative heat": "Tmax + cumulative heat", "Temp-only: all temperature features": "All temperature features",
       "Seasonality only (sin/cos day-of-year)": "Seasonality only", "Gradient boosting, tuned": "Gradient boosting (tuned)",
       "GAM-style spline logistic": "GAM-style splines (tuned)", "DLNM-style cross-basis": "DLNM-style cross-basis (tuned)",
       "Autoregressive (lagged ED excess)": "Autoregressive (lagged excess)"}


def panel(ax, s, x=-0.14, y=1.02):
    ax.text(x, y, f"({s})", transform=ax.transAxes, weight="bold", fontsize=9, va="bottom", ha="left")


def save(fig, name):
    p = os.path.join(FIG, name); fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    print("wrote", name)


def rd(n): return pd.read_csv(os.path.join(RR, n))


perf = rd("R1_model_performance.csv"); dnb = rd("R1_netbenefit_differences.csv"); oof = rd("R1_oof_predictions.csv")
meta = rd("R1_fold_origins_thresholds.csv")

# ---------------------------------------------------------------------------
# schematic helpers
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc, tc="white", fs=7.5, bold=False, ec=None, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", lw=lw,
                                edgecolor=ec or fc, facecolor=fc))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", color=tc, fontsize=fs, weight="bold" if bold else "normal",
            linespacing=1.25)


def arr(ax, a, b, c=GREY, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=lw, color=c, shrinkA=1, shrinkB=1))


# ---------------------------------------------------------------------------
# Fig 1 study design (two case studies, one protocol)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W2, 3.9)); ax.set_xlim(0, 190); ax.set_ylim(0, 100); ax.axis("off")
ax.text(46, 97, "Case study 1: Great Britain (daily)", ha="center", weight="bold", fontsize=8.5, color=BLUE)
ax.text(144, 97, "Case study 2: Spain (weekly)", ha="center", weight="bold", fontsize=8.5, color=VERM)
box(ax, 2, 80, 88, 12, "CET temperature | NESO demand, surplus | UKHSA ED visits\nDaily overlap: 10 Jul 2024 - 28 Jun 2026", "#DCEBF5", tc="black", fs=7)
box(ax, 100, 80, 88, 12, "Eurostat deaths | REE demand | ERA5 heat (4 cities)\nWeekly overlap: Jan 2015 - Apr 2026 (590 weeks)", "#F9E1D3", tc="black", fs=7)
box(ax, 2, 62, 88, 12, "233 warm-season days (83 + 122 + 28)\ntop-decile ED excess at 1, 3, 7 days", BLUE, fs=7.2)
box(ax, 100, 62, 88, 12, "192 summer weeks; 9 test summers\ntop-decile mortality excess at 1, 2 weeks", VERM, fs=7.2)
arr(ax, (46, 80), (46, 74.5)); arr(ax, (144, 80), (144, 74.5))
box(ax, 20, 38, 150, 18, "Shared prospective protocol (both case studies)\n"
    "threshold, imputation, scaling, coefficients, tuning, Platt calibration:\n"
    "fitted only on data available before each forecast origin; embargo; p$_t$ = 0.10 fixed a priori",
    "#F2F2F2", tc="black", fs=7.2, ec=GREY)
arr(ax, (46, 62), (70, 56.5)); arr(ax, (144, 62), (120, 56.5))
cards = [("Discrimination\nAUPRC with iid and\nblock-bootstrap CIs", BLUE), ("Calibration\nslope, intercept,\nECE, reliability", SKY),
         ("Decision value\nnet benefit vs\nbenchmarks", GREEN), ("Mechanism\nseasonal timing vs\ntarget-day heat", ORANGE),
         ("Frozen encoder\n13 Chronos-Bolt\nconfigs", PURPLE), ("Health-grid\ndependence,\njoint-alert bounds", GREY)]
for i, (t, c) in enumerate(cards):
    x0 = 3 + i*31; box(ax, x0, 8, 29, 22, t, c, tc="white" if c not in (SKY, ORANGE) else "black", fs=7)
    arr(ax, (95, 38), (x0+14.5, 30.5), lw=0.6)
ax.text(95, 2, "External consistency (not validation): 14-country weekly heat-mortality panel, 2015-2024", ha="center",
        fontsize=7, style="italic", color=GREY)
save(fig, "fig01_study_design.png")

# ---------------------------------------------------------------------------
# Fig 2 data flow
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W2, 4.3)); ax.set_xlim(0, 190); ax.set_ylim(0, 100); ax.axis("off")
gb = [("Merged daily GB panel: 92,977 days (1772-2026)", "#DCEBF5", "black"),
      ("Daily ED surveillance available from 7 Jul 2024\n(excluded: all days before the health series starts)", "#DCEBF5", "black"),
      ("Warm season (Jun-Sep) with complete features\n2024: 83 d (from 10 Jul) | 2025: 122 d | 2026: 28 d (June)", "#DCEBF5", "black"),
      ("GB modelling set: 233 days\n(24 red days if one full-sample threshold were used)", BLUE, "white"),
      ("Pooled test days: 190 / 185 / 175 at leads 1 / 3 / 7\n23 prospective red days at each lead; fold 1 has none", BLUE, "white")]
es = [("Eurostat weekly deaths, Spain: 590 weeks (2015-2026)", "#F9E1D3", "black"),
      ("Serfling baseline refitted at each origin;\n2020-2022 weeks excluded from every baseline fit", "#F9E1D3", "black"),
      ("Summer weeks (Jun-Sep): 192 weeks\nERA5 population-weighted heat; REE demand", "#F9E1D3", "black"),
      ("Spain modelling set: season-forward folds\ntest summers 2017-2025 (9 summers; data end Apr 2026)", VERM, "white"),
      ("Pooled test weeks: 157 (all) / 105 (excluding 2020-2022)\nred weeks 64 / 22 at a 1-week lead", VERM, "white")]
for col, xs in ((gb, 4), (es, 100)):
    for i, (t, c, tc) in enumerate(col):
        y = 84 - i*19; box(ax, xs, y, 86, 13, t, c, tc=tc, fs=7)
        if i: arr(ax, (xs+43, y+19), (xs+43, y+13.5))
ax.text(47, 98.5, "Great Britain (daily morbidity)", ha="center", weight="bold", color=BLUE, fontsize=8.5)
ax.text(143, 98.5, "Spain (weekly mortality)", ha="center", weight="bold", color=VERM, fontsize=8.5)
save(fig, "fig02_data_flow.png")

# ---------------------------------------------------------------------------
# Fig 3 (a) feature look-back, (b) prospective folds (lead 7)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(W2, 3.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.28)
ax = fig.add_subplot(gs[0]); panel(ax, "a")
feats = [("Lagged Tmax, Tmean", [-7, -3, -2, -1]), ("Lagged heat-degree", [-7, -3, -2, -1]),
         ("3-day cumulative heat", list(range(-2, 1))), ("7-day cumulative heat", list(range(-6, 1))),
         ("Heatwave flag", list(range(-2, 1))), ("Day-of-year harmonics", [0])]
for i, (nm, days) in enumerate(feats):
    yy = len(feats)-i
    ax.scatter(days, [yy]*len(days), s=16, color=BLUE, zorder=3)
    if len(days) > 1 and nm.startswith(("3-day", "7-day", "Heatwave")):
        ax.plot([min(days), max(days)], [yy, yy], color=BLUE, lw=3, alpha=.35)
ax.set_yticks(range(len(feats), 0, -1)); ax.set_yticklabels([f[0] for f in feats])
ax.axvline(0, color=BLACK, lw=0.8); ax.text(0, len(feats)+0.8, "origin t", ha="center", fontsize=7)
for L, c in ((1, ORANGE), (3, GREEN), (7, VERM)):
    ax.scatter([L], [0.2], marker="v", s=28, color=c, zorder=3); ax.text(L, -0.45, f"t+{L}", ha="center", fontsize=7, color=c)
ax.axvspan(0.02, 7.6, color=LGREY, alpha=.25, lw=0); ax.text(3.8, 6.55, "unknown at t", ha="center", fontsize=7, color=GREY)
ax.set_xlim(-7.8, 7.8); ax.set_ylim(-0.9, len(feats)+1.2); ax.set_xlabel("Day relative to forecast origin")
ax.set_title("Features known at the forecast origin", loc="left")
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.16)
dates = list(M["date"]); pos = {d: i for i, d in enumerate(dates)}
def ix(d):
    d = pd.Timestamp(d); s = pd.Series(dates); return int((s <= d).sum())-1
m7 = meta[meta.lead == 7].reset_index(drop=True)
for _, r in m7.iterrows():
    yy = 5-r["fold"]
    a0, a1 = ix(r["train_from"]), ix(r["train_to"]); b0, b1 = ix(r["origin"]), ix(r["test_to"])
    ax.barh(yy, a1-a0+1, left=a0, height=0.55, color=BLUE, alpha=.85)
    ax.barh(yy, b0-a1-1, left=a1+1, height=0.55, color=LGREY)
    ax.barh(yy, b1-b0+1, left=b0, height=0.55, color=ORANGE)
    ax.text(b1+3, yy, f"thr {r['thr']:.1f} | train {int(r['train_pos'])} / test {int(r['test_pos'])} red", va="center", fontsize=6.6)
for y0, lab in ((2024, "2024"), (2025, "2025"), (2026, "2026")):
    i0 = next(i for i, d in enumerate(dates) if d.year == y0)
    ax.axvline(i0-0.5, color=GREY, lw=0.5, ls=":"); ax.text(i0+2, 5.65, lab, fontsize=7, color=GREY)
ax.set_yticks(range(5, 0, -1)); ax.set_yticklabels([f"Fold {i+1}" for i in range(5)])
ax.set_xlim(0, 345); ax.set_ylim(0.4, 6.0); ax.set_xlabel("Warm-season day (concatenated; dotted lines = season start)")
ax.set_title("Prospective expanding-window folds (7-day lead)", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="training (labels observed before origin)"), Patch(color=LGREY, label="embargo"),
                   Patch(color=ORANGE, label="test")], loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.6, ncol=3)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "fig03_features_protocol.png")

# ---------------------------------------------------------------------------
# Fig 4 benchmarks: AUPRC by lead + forest of dNB at 7 days
# ---------------------------------------------------------------------------
models = list(COL)
fig = plt.figure(figsize=(W2, 3.5)); gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1], wspace=0.62)
ax = fig.add_subplot(gs[0]); panel(ax, "a")
for j, L in enumerate((1, 3, 7)):
    sub = perf[(perf.lead == L)].set_index("model")
    ax.plot([j-0.42, j+0.42], [sub.loc[models[0], "base"]]*2, color=BLACK, lw=0.6, ls="--")
    for k, mname in enumerate(models):
        x = j - 0.36 + k*0.09; r = sub.loc[mname]
        ax.errorbar(x, r["AUPRC"], yerr=[[r["AUPRC"]-r["AUPRC_lo"]], [r["AUPRC_hi"]-r["AUPRC"]]], fmt="o", ms=3.2,
                    color=COL[mname], elinewidth=0.8, capsize=0, mfc=COL[mname] if k else "white", mew=1.0)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 day", "3 days", "7 days"]); ax.set_xlabel("Forecast lead")
ax.set_ylabel("AUPRC (pooled out-of-fold, 95% CI)"); ax.set_ylim(0, 1); ax.set_title("Discrimination (dashed: base rate)", loc="left")
h = [plt.Line2D([], [], marker="o", ls="", color=COL[m], mfc="white" if i == 0 else COL[m], ms=4, label=LAB[m]) for i, m in enumerate(models)]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.15, -0.2), fontsize=6.4, handletextpad=0.2, ncol=3)
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.95)
order = ["Temp-only: lagged Tmax", "Temp-only: Tmax + cumulative heat", "Temp-only: all temperature features",
         "Rule: Tmax(t) >= 25 C", "Rule: Tmax(t) >= 27 C", "Rule: heatwave flag (3 d >= 25 C)", "DLNM-style cross-basis",
         "Gradient boosting, tuned", "GAM-style spline logistic", "Autoregressive (lagged ED excess)", "Seasonality only (sin/cos day-of-year)"]
lab2 = {**LAB, "Rule: Tmax(t) >= 25 C": "Rule: Tmax >= 25 °C", "Rule: Tmax(t) >= 27 C": "Rule: Tmax >= 27 °C",
        "Rule: heatwave flag (3 d >= 25 C)": "Rule: heatwave flag"}
d7 = dnb[dnb.lead == 7].set_index("comparator")
for i, c in enumerate(order):
    r = d7.loc[c]; y = len(order)-i
    col = COL.get(c, BLACK)
    ax.plot([r.blk_lo, r.blk_hi], [y, y], color=col, lw=0.8, alpha=.6)
    ax.plot([r.lo, r.hi], [y, y], color=col, lw=2.4, solid_capstyle="butt")
    ax.plot(r.dNB, y, "o", color="white", mec=col, ms=4, mew=1.2)
ax.axvline(0, color=BLACK, lw=0.6); ax.set_yticks(range(len(order), 0, -1)); ax.set_yticklabels([lab2[c] for c in order], fontsize=6.8)
ax.set_xlabel("Net-benefit difference at p$_t$ = 0.10\n(proposed minus comparator)")
ax.set_title("Decision value at a 7-day lead", loc="left")
ax.text(0.98, 0.02, "thick: iid bootstrap 95% CI\nthin: 14-day block bootstrap", transform=ax.transAxes, ha="right", fontsize=6.2, color=GREY)
save(fig, "fig04_benchmarks.png")

# ---------------------------------------------------------------------------
# Fig 5 decision curves by lead
# ---------------------------------------------------------------------------
grid = np.round(np.arange(0.03, 0.41, 0.01), 2)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=False)
for j, L in enumerate((1, 3, 7)):
    ax = axs[j]; panel(ax, "abc"[j], x=-0.2)
    for mname in ["Proposed (full, C=0.5)", "Temp-only: lagged Tmax", "Temp-only: all temperature features", "Seasonality only (sin/cos day-of-year)"]:
        s = oof[(oof.lead == L) & (oof.model == mname)]; y, p_ = s.y.values, s.p.values
        ax.plot(grid, [nb(y, p_, t) for t in grid], color=COL[mname], lw=1.3 if mname.startswith("Prop") else 1.0, label=LAB[mname])
        if mname.startswith("Prop"):
            b = np.array([boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=400) for t in grid])
            ax.fill_between(grid, b[:, 0], b[:, 1], color=BLUE, alpha=.15, lw=0)
    base = y.mean(); ax.plot(grid, base-(1-base)*grid/(1-grid), color=GREY, ls="--", lw=0.9, label="Treat all")
    ax.axhline(0, color=BLACK, lw=0.6, label="Treat none"); ax.axvline(0.10, color=GREY, lw=0.5, ls=":")
    ax.set_ylim(-0.05, 0.16); ax.set_xlim(0.03, 0.40); ax.set_xlabel("Threshold probability p$_t$")
    ax.set_title(f"{L}-day lead", loc="left")
    if j == 0: ax.set_ylabel("Net benefit")
h, l = axs[2].get_legend_handles_labels()
h.append(plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=.15, lw=0)); l.append("Proposed: 95% bootstrap band")
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=4, fontsize=6.4, frameon=False)
fig.subplots_adjust(wspace=0.32); save(fig, "fig05_decision_curves.png")

# ---------------------------------------------------------------------------
# Fig 6 calibration (reliability, proposed model)
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.45))
for j, L in enumerate((1, 3, 7)):
    ax = axs[j]; panel(ax, "abc"[j], x=-0.2)
    s = oof[(oof.lead == L) & (oof.model == "Proposed (full, C=0.5)")]; y, p_ = s.y.values, s.p.values
    q = pd.qcut(p_, 5, duplicates="drop"); g = pd.DataFrame({"y": y, "p": p_, "q": q}).groupby("q", observed=True)
    pm, om, nn = g.p.mean().values, g.y.mean().values, g.y.size().values
    z = 1.96; lo = (om + z*z/(2*nn) - z*np.sqrt(om*(1-om)/nn + z*z/(4*nn*nn)))/(1+z*z/nn)
    hi = (om + z*z/(2*nn) + z*np.sqrt(om*(1-om)/nn + z*z/(4*nn*nn)))/(1+z*z/nn)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls="--")
    ax.errorbar(pm, om, yerr=[om-lo, hi-om], fmt="o-", color=BLUE, ms=3.5, lw=1, elinewidth=0.8, capsize=0)
    ax.plot(p_, np.full_like(p_, -0.04) + np.random.default_rng(0).uniform(-0.012, 0.012, len(p_)), "|", color=GREY, ms=4, alpha=.5)
    r = perf[(perf.lead == L) & (perf.model == "Proposed (full, C=0.5)")].iloc[0]
    ax.text(0.03, 0.97, f"slope {r.cal_slope:.2f}\nintercept {r.cal_int:+.2f}\nECE {r.ECE:.3f}\nBrier {r.brier:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.5)
    ax.set_xlim(-0.01, 0.75); ax.set_ylim(-0.07, 0.75); ax.set_xlabel("Predicted probability"); ax.set_title(f"{L}-day lead", loc="left")
    if j == 0: ax.set_ylabel("Observed frequency (Wilson 95% CI)")
fig.subplots_adjust(wspace=0.32); save(fig, "fig06_calibration.png")

# ---------------------------------------------------------------------------
# Fig 7 sensitivity to validation choices
# ---------------------------------------------------------------------------
s2 = rd("R2_validation_sensitivity.csv"); s2 = s2[(s2.lead == 7)]
prim = s2[s2.config.str.startswith("Primary")]
rows = [(f"Primary, {r.pt}", r) for r in prim[prim.comparator == "lagged Tmax"].itertuples()]
oth = s2[~s2.config.str.startswith("Primary") & (s2.comparator == "lagged Tmax")]
rows += [(r.config, r) for r in oth.itertuples()]
fig, ax = plt.subplots(figsize=(W15, 4.3))
for i, (lab, r) in enumerate(rows):
    y = len(rows)-i
    alt = s2[(s2.config == r.config) & (s2.pt == r.pt) & (s2.comparator == "all temperature features")]
    col = GREY if "retrospective" in lab else BLUE
    ax.plot([r.blk_lo, r.blk_hi], [y+0.12, y+0.12], color=col, lw=0.7, alpha=.6)
    ax.plot([r.lo, r.hi], [y+0.12, y+0.12], color=col, lw=2.2, solid_capstyle="butt"); ax.plot(r.dNB, y+0.12, "o", color="white", mec=col, ms=3.6)
    if len(alt):
        a = alt.iloc[0]; ax.plot([a.lo, a.hi], [y-0.17, y-0.17], color=PURPLE, lw=2.2, solid_capstyle="butt")
        ax.plot(a.dNB, y-0.17, "s", color="white", mec=PURPLE, ms=3.2)
labs = [l.replace("Primary (pre-specified model; prospective threshold; p_t = 0.10)", "Primary").replace("p_t = 0.10 (primary)", "p$_t$ = 0.10 (primary analysis)").replace("p_t", "p$_t$").replace("platt_temporal", "time-ordered Platt")
        .replace("isotonic_temporal", "time-ordered isotonic").replace("none", "none") for l, _ in rows]
ax.set_yticks(range(len(rows), 0, -1)); ax.set_yticklabels(labs, fontsize=6.8); ax.axvline(0, color=BLACK, lw=0.6)
ax.set_xlabel("Net-benefit difference at a 7-day lead (proposed minus temperature-only alert)")
ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2.2, marker="o", mfc="white", label="vs lagged Tmax (as submitted)"),
                   plt.Line2D([], [], color=PURPLE, lw=2.2, marker="s", mfc="white", label="vs all temperature features")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.6, ncol=2)
ax.text(0.01, 0.01, "thick: iid 95% CI; thin: 14-day block bootstrap; grey: retrospective threshold (as submitted)", transform=ax.transAxes, ha="left", fontsize=6.2, color=GREY)
save(fig, "fig08_validation_sensitivity.png")

# ---------------------------------------------------------------------------
# Fig 8 mechanism: (a) red days cluster in early summer; (b) where week-ahead skill comes from
# ---------------------------------------------------------------------------
r3 = rd("R3_mechanism.csv")
fig = plt.figure(figsize=(W2, 2.9)); gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.28)
ax = fig.add_subplot(gs[0]); panel(ax, "a", x=-0.09)
x = np.arange(len(M)); thr = M["ed_excess"].quantile(0.9)
ax.bar(x, M["ed_excess"].clip(upper=40), width=1.0, color=np.where(M["ed_excess"] >= thr, VERM, LGREY))
for y0 in (2024, 2025, 2026):
    i0 = next(i for i, d in enumerate(M["date"]) if d.year == y0); ax.axvline(i0-0.5, color=GREY, lw=0.5, ls=":")
    ax.text(i0+1, 38, str(y0), fontsize=7, color=GREY)
for d0 in ("2025-06-01", "2026-06-01"):
    i0 = int((M["date"] < d0).sum()); i1 = int((M["date"] < pd.Timestamp(d0)+pd.Timedelta(days=30)).sum())
    ax.axvspan(i0-0.5, i1-0.5, color=YELLOW, alpha=.25, lw=0)
ax.text(len(M)-32, 31, "June 2026 peak = 138\n(axis truncated at 40)", ha="right", fontsize=6.4, color=GREY)
ax.set_ylim(-6, 42); ax.set_xlim(-1, len(M)); ax.set_ylabel("Heat/sunstroke ED excess (count)")
ax.set_xlabel("Warm-season day (Jun-Sep; shaded = June)"); ax.set_title("Red days (top decile, red) cluster in early summer", loc="left")
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.2)
show = [("Temperature + acclimatisation proxy (no calendar)", "Temperature only (+ acclim.)", PURPLE, "s"),
        ("Seasonality only", "Seasonality only", GREEN, "^"), ("Proposed (temperature + calendar)", "Proposed", BLUE, "o"),
        ("Imperfect prognosis (sd 3 degC)", "+ target-day Tmax, 3 °C error", GREY, "D"),
        ("Perfect-prognosis: proposed + target-day temperature", "+ observed target-day Tmax", BLACK, "D")]
for k, (m, lab, c, mk) in enumerate(show):
    s = r3[r3.model == m].sort_values("lead"); xx = np.array([0, 1, 2]) + (k-2)*0.1
    ax.errorbar(xx, s.AUPRC, yerr=[s.AUPRC-s.AUPRC_lo, s.AUPRC_hi-s.AUPRC], fmt=mk+"-", color=c, ms=3.4, lw=0.9,
                elinewidth=0.7, label=lab, mfc="white" if "error" in lab else c)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 day", "3 days", "7 days"]); ax.set_ylim(0, 1.0)
ax.set_ylabel("AUPRC (95% CI)"); ax.set_xlabel("Forecast lead"); ax.set_title("Source of week-ahead skill", loc="left")
ax.legend(loc="upper center", fontsize=6.0, bbox_to_anchor=(0.45, -0.2), ncol=2)
save(fig, "fig09_mechanism.png")

# ---------------------------------------------------------------------------
# Fig 9 frozen foundation model sensitivity
# ---------------------------------------------------------------------------
r4 = rd("R4_tsfm_sensitivity.csv")
fig, axs = plt.subplots(1, 3, figsize=(W2, 3.4), sharey=True)
cfgs = [c for c in r4.config.unique() if not c.startswith("A:")]
for j, L in enumerate((1, 3, 7)):
    ax = axs[j]; panel(ax, "abc"[j], x=-0.1 if j else -0.95, y=1.07)
    a = r4[(r4.strategy == "A") & (r4.lead == L)].iloc[0]
    ax.axvspan(a.AUPRC_lo, a.AUPRC_hi, color=BLUE, alpha=.12, lw=0); ax.axvline(a.AUPRC, color=BLUE, lw=1)
    for i, c in enumerate(cfgs):
        s = r4[(r4.config == c) & (r4.lead == L) & (r4.strategy.isin(["D", "FC"]))].iloc[0]; y = len(cfgs)-i
        col = ORANGE if s.strategy == "FC" else PURPLE
        ax.plot([s.AUPRC_lo, s.AUPRC_hi], [y, y], color=col, lw=1.6, solid_capstyle="butt"); ax.plot(s.AUPRC, y, "o", color="white", mec=col, ms=3.4)
    ax.set_title(f"{L}-day lead", loc="left"); ax.set_xlim(0, 1); ax.set_xlabel("AUPRC (95% CI)")
axs[0].set_yticks(range(len(cfgs), 0, -1)); axs[0].set_yticklabels([c.replace(" (as submitted)", "*") for c in cfgs], fontsize=6.6)
axs[2].legend(handles=[plt.Line2D([], [], color=BLUE, lw=1, label="engineered features (reference, 95% CI band)"),
                       plt.Line2D([], [], color=PURPLE, lw=1.6, marker="o", mfc="white", label="features + PCA of frozen embedding"),
                       plt.Line2D([], [], color=ORANGE, lw=1.6, marker="o", mfc="white", label="features + zero-shot Tmax forecast")],
              loc="upper center", fontsize=6.6, bbox_to_anchor=(-0.6, -0.17), ncol=3)
fig.subplots_adjust(wspace=0.12); save(fig, "fig10_foundation_model.png")

# ---------------------------------------------------------------------------
# Fig 10 health-grid dependence
# ---------------------------------------------------------------------------
dep = rd("R5_dependence_uncertainty.csv"); gm = rd("R5_grid_marginal.csv")
d0 = M.dropna(subset=["ed_excess", "grid_surplus"]); u = d0["ed_excess"].rank(pct=True); v = (-d0["grid_surplus"]).rank(pct=True)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1]))
ax = axs[0]; panel(ax, "a", x=-0.22)
both = (u > 0.9) & (v > 0.9)
ax.scatter(u[~both], v[~both], s=6, color=GREY, alpha=.6, lw=0); ax.scatter(u[both], v[both], s=18, color=VERM, lw=0)
ax.axvline(0.9, color=BLACK, lw=0.5, ls="--"); ax.axhline(0.9, color=BLACK, lw=0.5, ls="--")
t = dep[dep.stat == "Kendall tau"].iloc[0]
ax.text(0.03, 0.02, f"τ = {t.value:+.3f}\nblock 95% CI {t.blk_lo:+.2f} to {t.blk_hi:+.2f}\njoint >90th: 2 observed, 2.5 expected",
        transform=ax.transAxes, va="bottom", fontsize=6.3, bbox=dict(fc="white", ec=GREY, lw=0.4, alpha=0.9))
ax.set_xlabel("Health excess (rank)"); ax.set_ylabel("Grid stress (rank)"); ax.set_title("Joint distribution", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.22)
c = dep[dep.stat.str.startswith("chi") & (dep.country == "GB")].copy(); c["q"] = c.stat.str.extract(r"q=([0-9.]+)").astype(float)
ax.errorbar(c.q, c.value, yerr=[c.value-c.blk_lo, c.blk_hi-c.value], fmt="o", color=BLUE, ms=3.5, elinewidth=0.9, label="χ(q), block-bootstrap 95% CI")
ax.plot(c.q, c.chi_upper_bound, "v", color=VERM, ms=4, label="upper bound from Clopper-Pearson")
ax.axhline(0, color=BLACK, lw=0.5); ax.set_xlabel("Quantile q"); ax.set_ylabel("Upper-tail dependence χ(q)")
ax.set_ylim(-0.02, 0.55); ax.legend(fontsize=6.0, loc="upper left"); ax.set_title("Tail dependence", loc="left")
ax = axs[2]; panel(ax, "c", x=-0.22)
for k, (m, cc) in enumerate((("climate features + day-ahead surplus", BLUE), ("persistence (day-ahead surplus only)", GREY), ("climate features only", ORANGE))):
    s = gm[gm.model == m].sort_values("lead"); ax.bar(np.arange(3)+(k-1)*0.26, s.BSS_vs_climatology, width=0.24, color=cc, label=m)
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(["1 d", "3 d", "7 d"])
ax.set_ylabel("Brier skill vs climatology"); ax.set_title("Grid red-day marginal", loc="left"); ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1)
fig.subplots_adjust(wspace=0.42); save(fig, "fig11_dependence.png")

# ---------------------------------------------------------------------------
# Fig 11 Spain case study
# ---------------------------------------------------------------------------
sp = pd.read_csv(os.path.join(RES, "phase10_spain_weekly.csv"), parse_dates=["monday"])
su = sp[sp.monday.dt.month.isin(WARM)].dropna(subset=["excess", "tmax"])
r6 = rd("R6_spain_performance.csv"); tr6 = rd("R6_spain_threshold_range.csv")
fig, axs2 = plt.subplots(2, 3, figsize=(W2, 5.9)); axs = axs2[0]
ax = axs[0]; panel(ax, "a", x=-0.25)
for (lab, msk, c) in (("2015-2019", su.monday.dt.year < 2020, GREY), ("2020-2022", su.monday.dt.year.between(2020, 2022), LGREY),
                      ("2023-2026", su.monday.dt.year >= 2023, VERM)):
    ax.scatter(su.tmax[msk], su.excess[msk], s=7, color=c, label=lab, lw=0)
ax.axhline(0, color=BLACK, lw=0.5); ax.set_xlabel("Weekly max temperature (°C)"); ax.set_ylabel("Weekly excess deaths")
ax.legend(fontsize=6.2, loc="upper left"); ax.set_title("Heat and excess mortality", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.25)
sel = r6[r6["sample"] == "excluding 2020-22 test summers"]
ms = [("Proposed (temperature + calendar)", BLUE), ("Temp-only: weekly Tmax", VERM), ("Temp-only: Tmax + cumulative heat", ORANGE),
      ("Seasonality only", GREEN), ("Proposed + humidity", GREY), ("Perfect-prognosis (proposed + target-week Tmax)", BLACK)]
for k, (m, c) in enumerate(ms):
    s = sel[sel.model == m].sort_values("lead_weeks"); xx = np.array([0, 1]) + (k-2.5)*0.1
    ax.errorbar(xx, s.AUPRC, yerr=[s.AUPRC-s.AUPRC_lo, s.AUPRC_hi-s.AUPRC], fmt="o", color=c, ms=3.3, elinewidth=0.8,
                label=m.replace("Temp-only: ", "").replace("Perfect-prognosis (proposed + target-week Tmax)", "+ observed target-week Tmax"))
ax.axhline(sel.base.iloc[0], color=BLACK, lw=0.5, ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(["1 week", "2 weeks"])
ax.set_ylim(0, 1); ax.set_ylabel("AUPRC (95% CI)"); ax.set_title("Discrimination (excl. 2020-22)", loc="left"); ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax = axs[2]; panel(ax, "c", x=-0.25)
for comp, c, mk in (("Temp-only: weekly Tmax", VERM, "o"), ("Seasonality only", GREEN, "^")):
    s = tr6[(tr6["sample"] == "excluding 2020-22 test summers") & (tr6.lead_weeks == 1) & (tr6.comparator == comp)]
    ax.errorbar(s.pt + (0.006 if mk == "^" else -0.006), s.dNB, yerr=[s.dNB-s.lo, s.hi-s.dNB], fmt=mk, color=c, ms=3.4, elinewidth=0.9,
                label=f"vs {comp.replace('Temp-only: ', '')}")
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xlabel("Threshold probability p$_t$"); ax.set_ylabel("ΔNB (proposed − comparator)")
ax.set_title("Decision value, 1-week lead", loc="left"); ax.legend(fontsize=6.2, loc="upper left")
# row 2: decision curves (1 and 2 weeks) and reliability (1 week), as Figs. 5-6 for Great Britain
o6 = rd("R6_spain_oof_predictions.csv"); gsp = np.round(np.arange(0.03, 0.41, 0.01), 2)
for j, L in enumerate((1, 2)):
    ax = axs2[1, j]; panel(ax, "de"[j], x=-0.25)
    for m, c, lab in (("Proposed (temperature + calendar)", BLUE, "Proposed"), ("Temp-only: weekly Tmax", VERM, "Weekly Tmax"),
                      ("Seasonality only", GREEN, "Seasonality only")):
        q_ = o6[(o6.model == m) & (o6.lead_weeks == L)]; y, p_ = q_.y.values, q_.p.values
        ax.plot(gsp, [nb(y, p_, t) for t in gsp], color=c, lw=1.3 if lab == "Proposed" else 1.0, label=lab)
        if lab == "Proposed":
            bb = np.array([boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=400, block=4) for t in gsp])
            ax.fill_between(gsp, bb[:, 0], bb[:, 1], color=BLUE, alpha=.10, lw=0)
    base = y.mean(); ax.plot(gsp, base-(1-base)*gsp/(1-gsp), color=GREY, ls="--", lw=0.9, label="Treat all")
    ax.axhline(0, color=BLACK, lw=0.6, label="Treat none"); ax.axvline(0.10, color=GREY, lw=0.5, ls=":")
    ax.set_xlim(0.03, 0.40); ax.set_ylim(-0.05, 0.25); ax.set_xlabel("Threshold probability p$_t$"); ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curves, {L}-week lead", loc="left")
    if j == 0: ax.legend(fontsize=6.0, loc="upper right")
ax = axs2[1, 2]; panel(ax, "f", x=-0.3)
q_ = o6[(o6.model == "Proposed (temperature + calendar)") & (o6.lead_weeks == 1)]; y, p_ = q_.y.values, q_.p.values
qq = pd.qcut(p_, 5, duplicates="drop"); g = pd.DataFrame({"y": y, "p": p_, "q": qq}).groupby("q", observed=True)
pm, om, nn = g.p.mean().values, g.y.mean().values, g.y.size().values
z = 1.96; lo = (om + z*z/(2*nn) - z*np.sqrt(om*(1-om)/nn + z*z/(4*nn*nn)))/(1+z*z/nn)
hi = (om + z*z/(2*nn) + z*np.sqrt(om*(1-om)/nn + z*z/(4*nn*nn)))/(1+z*z/nn)
ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls="--")
ax.errorbar(pm, om, yerr=[om-lo, hi-om], fmt="o-", color=BLUE, ms=3.5, lw=1, elinewidth=0.8, capsize=0)
ax.plot(p_, np.full_like(p_, -0.04) + np.random.default_rng(0).uniform(-0.012, 0.012, len(p_)), "|", color=GREY, ms=4, alpha=.5)
rr6 = sel[(sel.model == "Proposed (temperature + calendar)") & (sel.lead_weeks == 1)].iloc[0]
ax.text(0.03, 0.97, f"slope {rr6.cal_slope:.2f}\nintercept {rr6.cal_int:+.2f}\nECE {rr6.ECE:.3f}\nBrier {rr6.brier:.3f}", transform=ax.transAxes,
        ha="left", va="top", fontsize=6.5)
ax.set_xlim(-0.01, 1.0); ax.set_ylim(-0.07, 1.0); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
ax.set_title("Calibration, 1-week lead", loc="left")
fig.subplots_adjust(wspace=0.5, hspace=0.78); save(fig, "fig07_spain.png")

# ---------------------------------------------------------------------------
# Fig 12 multi-country external consistency
# ---------------------------------------------------------------------------
mc = pd.read_csv(os.path.join(RES, "phase11_multicountry.csv")).sort_values("r")
z = np.arctanh(mc.r); se = 1/np.sqrt(mc.n_summer-3); lo, hi = np.tanh(z-1.96*se), np.tanh(z+1.96*se)
srt = mc.sort_values("p").reset_index(drop=True); bh = set(srt.loc[[srt.p.iloc[k] <= 0.05*(k+1)/len(srt) for k in range(len(srt))], "country"])
fig, ax = plt.subplots(figsize=(W15, 3.0))
yy = np.arange(len(mc))
for i, r in enumerate(mc.itertuples()):
    c = BLUE if r.country in bh else GREY
    ax.plot([lo.iloc[i], hi.iloc[i]], [i, i], color=c, lw=2, solid_capstyle="butt"); ax.plot(r.r, i, "o", color="white", mec=c, ms=4)
    ax.text(0.83, i, f"{r.gpd_xi:+.2f}", va="center", fontsize=6.6, color=VERM if r.gpd_xi > 0 else GREY)
ax.text(0.83, len(mc)-0.2, "GPD ξ", ha="center", fontsize=6.8, weight="bold")
ax.set_yticks(yy); ax.set_yticklabels(mc.country); ax.axvline(0, color=BLACK, lw=0.6); ax.set_xlim(-0.3, 0.9)
ax.set_xlabel("Summer heat-excess mortality correlation r (95% CI; weekly, 2015-2024, pandemic years excluded)")
ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="significant after Benjamini-Hochberg (q = 0.05)"),
                   plt.Line2D([], [], color=GREY, lw=2, label="not significant")], loc="lower right", fontsize=6.4)
save(fig, "fig13_multicountry.png")

# ---------------------------------------------------------------------------
# Fig 13 secondary analyses
# ---------------------------------------------------------------------------
hum = rd("R7_humidity_incremental.csv"); reg = pd.read_csv(os.path.join(RES, "phase9_regional_coupling.csv")).sort_values("rho_region_matched")
eq = pd.read_csv(os.path.join(RES, "phase6_equity_by_decile.csv"))
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1]))
ax = axs[0]; panel(ax, "a", x=-0.3)
ax.errorbar([0, 1, 2], hum.dAUPRC, yerr=[hum.dAUPRC-hum.lo, hum.hi-hum.dAUPRC], fmt="o", color=BLUE, ms=3.5, elinewidth=1.6, capsize=0)
ax.errorbar([0, 1, 2], hum.dAUPRC, yerr=[hum.dAUPRC-hum.blk_lo, hum.blk_hi-hum.dAUPRC], fmt="none", ecolor=BLUE, elinewidth=0.6, alpha=.6)
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 d", "3 d", "7 d"]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("ΔAUPRC (+ humidity − dry-bulb)"); ax.set_title("Humidity", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.45)
ax.barh(np.arange(len(reg)), reg.rho_region_matched, color=np.where(reg.rho_region_matched > 0, VERM, SKY), height=0.6, label="region-matched")
ax.plot(reg.rho_national_CET, np.arange(len(reg)), "|", color=BLACK, ms=7, mew=1.2, label="national CET")
ax.set_yticks(np.arange(len(reg))); ax.set_yticklabels(reg.region, fontsize=6.8); ax.axvline(0, color=BLACK, lw=0.6)
ax.set_xlabel("Within-summer heat-ED correlation"); ax.set_title("Regional exposure", loc="left"); ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax = axs[2]; panel(ax, "c", x=-0.32)
from scipy.stats import spearmanr
rr = spearmanr(eq.decile, eq.heat_slope)
ax.plot(eq.decile, eq.heat_slope*1000, "o-", color=PURPLE, ms=3.5, lw=1); ax.axhline(0, color=BLACK, lw=0.6)
ax.set_xlabel("IMD decile (1 = most deprived)"); ax.set_ylabel("Heat-mortality slope (×10$^{-3}$)")
ax.text(0.25, 0.86, f"Spearman ρ = {rr[0]:+.2f}, p = {rr[1]:.2f}", transform=ax.transAxes, fontsize=6.6)
ax.set_title("Deprivation (England)", loc="left"); ax.set_xticks(range(1, 11))
fig.subplots_adjust(wspace=0.75); save(fig, "fig12_secondary.png")

# ---------------------------------------------------------------------------
# Graphical abstract (Elsevier: >= 1328 x 531 px, readable at 13 x 5 cm)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13.28, 5.31)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 133); ax.set_ylim(0, 53); ax.axis("off")
box(ax, 1, 4, 30, 45, "", "#F2F2F2", ec=GREY)
ax.text(16, 45, "Open data, two case studies", ha="center", weight="bold", fontsize=13)
ax.text(16, 36, "Great Britain\n233 warm-season days\ndaily heat-illness ED visits", ha="center", fontsize=11.5, color=BLUE, linespacing=1.3)
ax.text(16, 21, "Spain\n192 summer weeks\nweekly all-cause mortality", ha="center", fontsize=11.5, color=VERM, linespacing=1.3)
ax.text(16, 8, "+ grid stress, temperature, ERA5", ha="center", fontsize=10.5, color=GREY)
arr(ax, (31.5, 26.5), (36.5, 26.5), lw=2.4)
box(ax, 37, 4, 30, 45, "", "#F2F2F2", ec=GREY)
ax.text(52, 45, "Strictly prospective test", ha="center", weight="bold", fontsize=13)
for i, t in enumerate(["threshold, scaling, fit,\ntuning, calibration:\npast data only", "a-priori decision\nthreshold p$_t$ = 0.10",
                       "6 temperature-only alerts,\nGAM, DLNM, tuned boosting", "13 frozen Chronos-Bolt\nconfigurations"]):
    ax.text(52, 36-i*9.2, t, ha="center", va="center", fontsize=10.5, linespacing=1.2)
arr(ax, (67.5, 26.5), (72.5, 26.5), lw=2.4)
box(ax, 73, 4, 59, 45, "", "#F2F2F2", ec=GREY)
ax.text(102.5, 45, "What survives", ha="center", weight="bold", fontsize=13)
ax2 = fig.add_axes([0.655, 0.2, 0.13, 0.56])
d7 = dnb[dnb.lead == 7].set_index("comparator")
vals = [("Lagged Tmax", "Temp-only: lagged Tmax"), ("Tmax + cum. heat", "Temp-only: Tmax + cumulative heat"),
        ("All temperature", "Temp-only: all temperature features"), ("Seasonality only", "Seasonality only (sin/cos day-of-year)")]
for i, (l, k) in enumerate(vals):
    r = d7.loc[k]; y = len(vals)-i; c = GREEN if "Season" in l else BLUE
    ax2.plot([r.lo, r.hi], [y, y], color=c, lw=3, solid_capstyle="butt"); ax2.plot(r.dNB, y, "o", color="white", mec=c, ms=6, mew=1.5)
ax2.axvline(0, color=BLACK, lw=0.8); ax2.set_yticks(range(len(vals), 0, -1)); ax2.set_yticklabels([v[0] for v in vals], fontsize=9.5)
ax2.set_xlabel("7-day net-benefit gain\nof the calibrated model", fontsize=9.5); ax2.tick_params(labelsize=9)
ax.text(120.5, 38.5, "GB: beats every temperature-\nonly alert at 7 days (+0.048)", ha="center", fontsize=10.2, color=BLUE, linespacing=1.2)
ax.text(120.5, 29.5, "...because of early-summer\ntiming, not recent heat", ha="center", fontsize=10.2, color=GREEN, linespacing=1.2)
ax.text(120.5, 20.5, "Spain: no gain over weekly\nTmax alert (-0.013)", ha="center", fontsize=10.2, color=VERM, linespacing=1.2)
ax.text(120.5, 9.5, "Frozen encoder: no gain\nTarget-day Tmax forecast:\nAUPRC 0.26 \u2192 0.76-0.82", ha="center", fontsize=10.2, color=BLACK, linespacing=1.2)
fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=300); plt.close(fig); print("wrote graphical_abstract.png")
