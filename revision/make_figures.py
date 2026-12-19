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
from common import M, P, FEATS, OUT as RR, RES, ROOT, nb, boot_stat, WARM, BLOCK_GB, BLOCK_ES, sort_by_date

FIG = os.path.join(ROOT, "figures_revision"); os.makedirs(FIG, exist_ok=True)
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42, "axes.titlepad": 4})
MM = 1/25.4; W1, W15, W2 = 90*MM, 140*MM, 190*MM
BLUE, VERM, ORANGE, PURPLE, GREEN, SKY, YELLOW = "#0072B2", "#D55E00", "#E69F00", "#CC79A7", "#009E73", "#56B4E9", "#F0E442"
GREY, LGREY, BROWN, BLACK = "#4D4D4D", "#BDBDBD", "#8C510A", "#000000"
COL = {"Proposed (full, C=0.5)": BLUE, "Temp-only: lagged Tmax": VERM, "Temp-only: Tmax + cumulative heat": ORANGE,
       "Temp-only: all temperature features": PURPLE, "Seasonality only (sin/cos day-of-year)": GREEN,
       "Gradient boosting, tuned": SKY, "GAM-style spline logistic": GREY, "DLNM-style lagged-temperature logistic": "#999999",
       "Autoregressive (published ED excess)": BROWN}
LAB = {"Proposed (full, C=0.5)": "Proposed (temperature + calendar)", "Temp-only: lagged Tmax": "Lagged Tmax (as submitted)",
       "Temp-only: Tmax + cumulative heat": "Tmax + cumulative heat", "Temp-only: all temperature features": "All temperature features",
       "Seasonality only (sin/cos day-of-year)": "Seasonality only", "Gradient boosting, tuned": "Gradient boosting (tuned)",
       "GAM-style spline logistic": "GAM-style splines (tuned)", "DLNM-style lagged-temperature logistic": "DLNM-style logistic (tuned)",
       "Autoregressive (published ED excess)": "Autoregressive (published excess)"}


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
ax.text(46, 97, "Case study 1: England (daily)", ha="center", weight="bold", fontsize=8.5, color=BLUE)
ax.text(144, 97, "Case study 2: Spain (weekly)", ha="center", weight="bold", fontsize=8.5, color=VERM)
box(ax, 2, 80, 88, 12, "HadCET temperature | UKHSA ED visits | NESO surplus (GB)\nDaily overlap: 10 Jul 2024 - 28 Jun 2026", "#DCEBF5", tc="black", fs=7)
box(ax, 100, 80, 88, 12, "Eurostat deaths | REE demand | ERA5 heat (4 cities)\nWeekly overlap: Jan 2015 - Apr 2026 (590 weeks)", "#F9E1D3", tc="black", fs=7)
box(ax, 2, 62, 88, 12, "233 warm-season days (83 + 122 + 28)\ntop-decile ED excess at 1, 3, 7 days", BLUE, fs=7.2)
box(ax, 100, 62, 88, 12, "192 summer weeks; 9 test summers\ntop-decile mortality excess at 1, 2 weeks", VERM, fs=7.2)
arr(ax, (46, 80), (46, 74.5)); arr(ax, (144, 80), (144, 74.5))
box(ax, 20, 38, 150, 18, "Shared retrospective temporal protocol (both case studies)\n"
    "threshold, imputation, scaling, coefficients, tuning, calibration: fitted only on outcomes\n"
    "published before each forecast origin (7-day delay); p$_t$ = 0.10 fixed in this revision",
    "#F2F2F2", tc="black", fs=7.2, ec=GREY)
arr(ax, (46, 62), (70, 56.5)); arr(ax, (144, 62), (120, 56.5))
cards = [("Discrimination\nAP with block-\nbootstrap CIs", BLUE), ("Calibration\nslope, intercept,\nreliability", SKY),
         ("Decision value\nnet benefit vs\nmodels, rules", GREEN), ("Forecasts\narchived NWP\nand oracle", ORANGE),
         ("Hold-out\nJul-Sep 2026,\nJune 2026 cutoff", BLACK), ("Frozen encoder\nChronos-Bolt,\npaired tests", PURPLE),
         ("Health-grid\ndependence,\njoint alerts", GREY)]
for i, (t, c) in enumerate(cards):
    x0 = 2 + i*26.8; box(ax, x0, 8, 25.2, 22, t, c, tc="white" if c not in (SKY, ORANGE) else "black", fs=6.8)
    arr(ax, (95, 38), (x0+12.6, 30.5), lw=0.6)
ax.text(95, 2, "External consistency (not validation): 14-country weekly heat-mortality panel, 2015-2024", ha="center",
        fontsize=7, style="italic", color=GREY)
save(fig, "fig01_study_design.png")

# ---------------------------------------------------------------------------
# Fig 2 data flow
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W2, 4.3)); ax.set_xlim(0, 190); ax.set_ylim(0, 100); ax.axis("off")
gb = [("Merged daily panel: 92,977 days (1772-2026)", "#DCEBF5", "black"),
      ("Daily ED surveillance available from 7 Jul 2024\n(excluded: all days before the health series starts)", "#DCEBF5", "black"),
      ("Warm season (Jun-Sep) with complete features\n2024: 83 d (from 10 Jul) | 2025: 122 d | 2026: 28 d (June)", "#DCEBF5", "black"),
      ("England modelling set: 233 days\n(24 red days if one full-sample threshold were used)", BLUE, "white"),
      ("Pooled test days: 190 / 185 / 175 at leads 1 / 3 / 7\n23 / 24 / 24 red days (origin-specific thresholds)", BLUE, "white"),
      ("2026 hold-out, cutoff 29 Jun: 29 Jun - 27 Sep 2026\n90 / 88 / 84 origins, 11 red days at each lead", BLACK, "white")]
es = [("Eurostat weekly deaths, Spain: 590 weeks (2015-2026)", "#F9E1D3", "black"),
      ("Serfling baseline refitted at each summer's first origin;\n2020-2022 weeks excluded from every baseline fit", "#F9E1D3", "black"),
      ("Summer weeks (Jun-Sep): 192 weeks\nERA5 population-weighted heat; REE demand", "#F9E1D3", "black"),
      ("Spain modelling set: season-forward folds\ntest summers 2017-2025 (9 summers; data end Apr 2026)", VERM, "white"),
      ("Origin and target weeks both in Jun-Sep; deaths used\nwith a one-week delay", VERM, "white"),
      ("Pooled test weeks: 148 (all) / 99 (excluding 2020-2022)\nred weeks 59 / 20 at a 1-week lead", VERM, "white")]
for col, xs in ((gb, 4), (es, 100)):
    for i, (t, c, tc) in enumerate(col):
        y = 84 - i*16.2; box(ax, xs, y, 86, 11.8, t, c, tc=tc, fs=6.8)
        if i: arr(ax, (xs+43, y+16.2), (xs+43, y+12.3))
ax.text(47, 98.5, "England (daily morbidity)", ha="center", weight="bold", color=BLUE, fontsize=8.5)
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
    ax.text(b1+3, yy, f"thr {r['thr']:.1f} | train {int(r['train_pos'])} / test {int(r['test_pos'])} red", va="center", fontsize=7)
for y0, lab in ((2024, "2024"), (2025, "2025"), (2026, "2026")):
    i0 = next(i for i, d in enumerate(dates) if d.year == y0)
    ax.axvline(i0-0.5, color=GREY, lw=0.5, ls=":"); ax.text(i0+2, 5.65, lab, fontsize=7, color=GREY)
ax.set_yticks(range(5, 0, -1)); ax.set_yticklabels([f"Fold {i+1}" for i in range(5)])
ax.set_xlim(0, 345); ax.set_ylim(0.4, 6.0); ax.set_xlabel("Warm-season day (concatenated; dotted lines = season start)")
ax.set_title("Expanding-window folds (7-day lead)", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="training origins (outcome published by test origin)"), Patch(color=LGREY, label="gap + publication delay"),
                   Patch(color=ORANGE, label="test")], loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, ncol=2)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "fig03_features_protocol.png")

# ---------------------------------------------------------------------------
# Fig 4 benchmarks: AUPRC by lead + forest of dNB at 7 days
# ---------------------------------------------------------------------------
models = list(COL)
fig = plt.figure(figsize=(W2, 3.5)); gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1], wspace=1.0)
ax = fig.add_subplot(gs[0]); panel(ax, "a")
for j, L in enumerate((1, 3, 7)):
    sub = perf[(perf.lead == L)].set_index("model")
    ax.plot([j-0.42, j+0.42], [sub.loc[models[0], "base"]]*2, color=BLACK, lw=0.6, ls="--")
    for k, mname in enumerate(models):
        x = j - 0.36 + k*0.09; r = sub.loc[mname]
        ax.errorbar(x, r["AUPRC"], yerr=[[r["AUPRC"]-r["AUPRC_lo"]], [r["AUPRC_hi"]-r["AUPRC"]]], fmt="o", ms=3.2,
                    color=COL[mname], elinewidth=0.8, capsize=0, mfc=COL[mname] if k else "white", mew=1.0)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 day", "3 days", "7 days"]); ax.set_xlabel("Forecast lead")
ax.set_ylabel("Average precision (pooled out-of-fold, 95% CI)"); ax.set_ylim(0, 1); ax.set_title("Discrimination", loc="left")
h = [plt.Line2D([], [], marker="o", ls="", color=COL[m], mfc="white" if i == 0 else COL[m], ms=4, label=LAB[m]) for i, m in enumerate(models)]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.15, -0.2), fontsize=7, handletextpad=0.2, ncol=3)
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.95)
order = ["Temp-only: lagged Tmax", "Temp-only: Tmax + cumulative heat", "Temp-only: all temperature features",
         "Rule: Tmax(t) >= 25 C", "Rule: Tmax(t) >= 27 C", "Rule: heatwave flag (3 d >= 25 C)", "DLNM-style lagged-temperature logistic",
         "Gradient boosting, tuned", "GAM-style spline logistic", "Autoregressive (published ED excess)", "Seasonality only (sin/cos day-of-year)",
         "Alert every day", "Never alert"]
lab2 = {**LAB, "Rule: Tmax(t) >= 25 C": "Rule: Tmax >= 25 °C", "Rule: Tmax(t) >= 27 C": "Rule: Tmax >= 27 °C",
        "Rule: heatwave flag (3 d >= 25 C)": "Rule: heatwave flag", "Alert every day": "Alert every day", "Never alert": "Never alert"}
d7 = dnb[dnb.lead == 7].set_index("comparator")
for i, c in enumerate(order):
    r = d7.loc[c]; y = len(order)-i
    col = COL.get(c, BLACK)
    ax.plot([r.blk_lo, r.blk_hi], [y, y], color=col, lw=0.8, alpha=.6)
    ax.plot([r.lo, r.hi], [y, y], color=col, lw=2.4, solid_capstyle="butt")
    ax.plot(r.dNB, y, "o", color="white", mec=col, ms=4, mew=1.2)
ax.axvline(0, color=BLACK, lw=0.6); ax.set_yticks(range(len(order), 0, -1)); ax.set_yticklabels([lab2[c] for c in order], fontsize=7)
ax.set_xlabel("Net-benefit difference at p$_t$ = 0.10 (proposed minus comparator)\nthick: iid bootstrap 95% CI; thin: 14-day calendar block bootstrap")
ax.set_title("Decision value at a 7-day lead", loc="left")
save(fig, "fig04_benchmarks.png")

# ---------------------------------------------------------------------------
# Fig 5 decision curves by lead
# ---------------------------------------------------------------------------
grid = np.round(np.arange(0.03, 0.41, 0.01), 2)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=False)
for j, L in enumerate((1, 3, 7)):
    ax = axs[j]; panel(ax, "abc"[j], x=-0.2)
    for mname in ["Proposed (full, C=0.5)", "Temp-only: lagged Tmax", "Temp-only: all temperature features", "Seasonality only (sin/cos day-of-year)"]:
        s = oof[(oof.lead == L) & (oof.model == mname)].sort_values("date"); y, p_ = s.y.values, s.p.values
        ax.plot(grid, [nb(y, p_, t) for t in grid], color=COL[mname], lw=1.3 if mname.startswith("Prop") else 1.0, label=LAB[mname])
        if mname.startswith("Prop"):
            b = np.array([boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=500, block=BLOCK_GB, dates=pd.to_datetime(s.date).values) for t in grid])
            ax.fill_between(grid, b[:, 0], b[:, 1], color=BLUE, alpha=.15, lw=0)
    base = y.mean(); ax.plot(grid, base-(1-base)*grid/(1-grid), color=GREY, ls="--", lw=0.9, label="Treat all")
    ax.axhline(0, color=BLACK, lw=0.6, label="Treat none"); ax.axvline(0.10, color=GREY, lw=0.5, ls=":")
    ax.set_ylim(-0.05, 0.16); ax.set_xlim(0.03, 0.40); ax.set_xlabel("Threshold probability p$_t$")
    ax.set_title(f"{L}-day lead", loc="left")
    if j == 0: ax.set_ylabel("Net benefit")
h, l = axs[2].get_legend_handles_labels()
h.append(plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=.15, lw=0)); l.append("Proposed: 95% block-bootstrap band")
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=4, fontsize=7, frameon=False)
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
            ha="left", va="top", fontsize=7)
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
fig, ax = plt.subplots(figsize=(W15, 5.0))
for i, (lab, r) in enumerate(rows):
    y = len(rows)-i
    col = GREY if "retrospective" in lab else BLUE
    ax.plot([r.blk_lo, r.blk_hi], [y+0.2, y+0.2], color=col, lw=1.6, solid_capstyle="butt"); ax.plot(r.dNB, y+0.2, "o", color="white", mec=col, ms=3.6)
    for comp, cc, mk, off in (("all temperature features", PURPLE, "s", -0.05), ("seasonality only", GREEN, "^", -0.3)):
        alt = s2[(s2.config == r.config) & (s2.pt == r.pt) & (s2.comparator == comp)]
        if len(alt):
            a = alt.iloc[0]; ax.plot([a.blk_lo, a.blk_hi], [y+off, y+off], color=cc, lw=1.6, solid_capstyle="butt")
            ax.plot(a.dNB, y+off, mk, color="white", mec=cc, ms=3.2)
labs = [l.replace("Primary (designated model; origin-specific threshold; 7-day publication delay; p_t = 0.10)", "Primary")
        .replace("p_t = 0.10 (primary)", "p$_t$ = 0.10 (primary analysis)").replace("p_t", "p$_t$").replace("platt_temporal", "time-ordered Platt")
        .replace("isotonic_temporal", "time-ordered isotonic") for l, _ in rows]
ax.set_yticks(range(len(rows), 0, -1)); ax.set_yticklabels(labs, fontsize=7); ax.axvline(0, color=BLACK, lw=0.6)
ax.set_xlabel("Net-benefit difference at a 7-day lead (proposed minus comparator)")
ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=1.6, marker="o", mfc="white", label="vs lagged Tmax"),
                   plt.Line2D([], [], color=PURPLE, lw=1.6, marker="s", mfc="white", label="vs all temperature features"),
                   plt.Line2D([], [], color=GREEN, lw=1.6, marker="^", mfc="white", label="vs seasonality only")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, ncol=3)
ax.text(0.01, 0.01, "bars: 14-day calendar block-bootstrap 95% CI; grey: retrospective threshold (as submitted)", transform=ax.transAxes, ha="left", fontsize=7, color=GREY)
save(fig, "fig08_validation_sensitivity.png")

# ---------------------------------------------------------------------------
# Fig 8 mechanism: (a) red days cluster in early summer; (b) where week-ahead skill comes from
# ---------------------------------------------------------------------------
r3 = rd("R3_mechanism.csv"); c3 = rd("R3_contrasts.csv")
fig = plt.figure(figsize=(W2, 5.4)); gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], wspace=1.0, hspace=0.75)
ax = fig.add_subplot(gs[0, :]); panel(ax, "a", x=-0.06)
x = np.arange(len(M)); thr = M["ed_excess"].quantile(0.9)
ax.bar(x, M["ed_excess"].clip(upper=40), width=1.0, color=np.where(M["ed_excess"] >= thr, VERM, LGREY))
for y0 in (2024, 2025, 2026):
    i0 = next(i for i, d in enumerate(M["date"]) if d.year == y0); ax.axvline(i0-0.5, color=GREY, lw=0.5, ls=":")
    ax.text(i0+1, 38, str(y0), fontsize=7, color=GREY)
for d0 in ("2025-06-01", "2026-06-01"):
    i0 = int((M["date"] < d0).sum()); i1 = int((M["date"] < pd.Timestamp(d0)+pd.Timedelta(days=30)).sum())
    ax.axvspan(i0-0.5, i1-0.5, color=YELLOW, alpha=.25, lw=0)
ax.text(len(M)-32, 31, "June 2026 peak = 138\n(axis truncated at 40)", ha="right", fontsize=7, color=GREY)
ax.set_ylim(-6, 42); ax.set_xlim(-1, len(M)); ax.set_ylabel("ED excess (count)")
ax.set_xlabel("Warm-season day (Jun-Sep; shaded = June)"); ax.set_title("Days above the full-sample 90th percentile (red; display only) cluster in early summer", loc="left")
ax = fig.add_subplot(gs[1, 0]); panel(ax, "b", x=-0.12)
show = [("Temp-only: lagged Tmax", "Lagged Tmax", VERM, "o", False), ("Seasonality only", "Seasonality only", GREEN, "^", False),
        ("Proposed (temperature + calendar)", "Proposed", BLUE, "o", False),
        ("Archived forecast: lagged Tmax + forecast", "Lagged Tmax + archived forecast", VERM, "s", True),
        ("Archived forecast: seasonality + forecast", "Seasonality + archived forecast", GREEN, "^", True),
        ("Archived forecast: proposed + forecast", "Proposed + archived forecast", BLUE, "s", True),
        ("ORACLE perfect prognosis: proposed + observed target-day temperature", "Oracle: observed target-day Tmax", BLACK, "D", True)]
for k, (m, lab, c, mk, hollow) in enumerate(show):
    s = r3[r3.model == m].sort_values("lead"); xx = np.array([0, 1, 2]) + (k-3)*0.08
    ax.errorbar(xx, s.AUPRC, yerr=[s.AUPRC-s.AUPRC_lo, s.AUPRC_hi-s.AUPRC], fmt=mk, color=c, ms=3.6, lw=0.9,
                elinewidth=0.8, label=lab, mfc="white" if hollow else c)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 day", "3 days", "7 days"]); ax.set_ylim(0, 1.0)
ax.set_ylabel("Average precision (95% CI)"); ax.set_xlabel("Forecast lead"); ax.set_title("With and without forecasts", loc="left")
ax.legend(loc="upper center", fontsize=7, bbox_to_anchor=(0.5, -0.25), ncol=2)
ax = fig.add_subplot(gs[1, 1]); panel(ax, "c", x=-0.95)
sel = [("[lagged Tmax + archived forecast] minus [lagged Tmax]", "Forecast added to lagged Tmax"),
       ("[proposed + archived forecast] minus [proposed]", "Forecast added to proposed"),
       ("[proposed + archived forecast] minus [lagged Tmax + archived forecast]", "Proposed vs lagged Tmax, both with forecast"),
       ("[proposed + archived forecast] minus [seasonality + archived forecast]", "Proposed vs seasonality, both with forecast"),
       ("[proposed + archived forecast] minus [GAM-style + archived forecast]", "Proposed vs GAM-style, both with forecast"),
       ("[ORACLE perfect prognosis] minus [proposed]", "Oracle target-day Tmax added"),
       ("[acclimatisation proxy] minus [proposed]", "Acclim. proxy instead of calendar")]
c7 = c3[c3.lead == 7].set_index("contrast")
for i, (k, lab) in enumerate(sel):
    r = c7.loc[k]; y = len(sel)-i; cc = BLACK if "Oracle" in lab else (ORANGE if "orecast" in lab else PURPLE)
    ax.plot([r.blk_lo, r.blk_hi], [y, y], color=cc, lw=1.8, solid_capstyle="butt"); ax.plot(r.dNB, y, "o", color="white", mec=cc, ms=4)
ax.axvline(0, color=BLACK, lw=0.6); ax.set_yticks(range(len(sel), 0, -1)); ax.set_yticklabels([l for _, l in sel], fontsize=7)
ax.set_xlabel("ΔNB at 7 days (block 95% CI)"); ax.set_title("What forecasts add (7 days)", loc="left")
save(fig, "fig09_mechanism.png")

# ---------------------------------------------------------------------------
# Fig 9 frozen foundation model sensitivity
# ---------------------------------------------------------------------------
r4 = rd("R4_tsfm_sensitivity.csv")
fig, axs = plt.subplots(1, 3, figsize=(W2, 3.7), sharey=True)
cfgs = [c for c in r4.config.unique() if not c.startswith("A:")]
for j, L in enumerate((1, 3, 7)):
    ax = axs[j]; panel(ax, "abc"[j], x=-0.1 if j else -1.05, y=1.07)
    for i, c in enumerate(cfgs):
        s = r4[(r4.config == c) & (r4.lead == L) & (r4.strategy.isin(["D", "FC"]))].iloc[0]; y = len(cfgs)-i
        col = ORANGE if s.strategy == "FC" else PURPLE
        ax.plot([s.dAUPRC_blk_lo, s.dAUPRC_blk_hi], [y, y], color=col, lw=1.6, solid_capstyle="butt"); ax.plot(s.dAUPRC_vs_A, y, "o", color="white", mec=col, ms=3.4)
    ax.axvline(0, color=BLUE, lw=1)
    ax.set_title(f"{L}-day lead", loc="left"); ax.set_xlim(-0.55, 0.55); ax.set_xlabel("ΔAP vs engineered features\n(paired, block 95% CI)")
axs[0].set_yticks(range(len(cfgs), 0, -1)); axs[0].set_yticklabels([c.replace(" (as submitted)", "*").replace(", context ends t-1", ", ends t-1") for c in cfgs], fontsize=7)
axs[2].legend(handles=[plt.Line2D([], [], color=PURPLE, lw=1.6, marker="o", mfc="white", label="features + PCA of frozen embedding"),
                       plt.Line2D([], [], color=ORANGE, lw=1.6, marker="o", mfc="white", label="features + zero-shot Tmax forecast")],
              loc="upper center", fontsize=7, bbox_to_anchor=(-0.6, -0.27), ncol=2)
fig.subplots_adjust(wspace=0.12); save(fig, "fig10_foundation_model.png")

# ---------------------------------------------------------------------------
# Fig 10 health-grid dependence
# ---------------------------------------------------------------------------
dep = rd("R5_dependence_uncertainty.csv"); gm = rd("R5_grid_marginal.csv")
d0 = M.dropna(subset=["ed_excess", "grid_surplus"]); u = d0["ed_excess"].rank(pct=True); v = (-d0["grid_surplus"]).rank(pct=True)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1]))
ax = axs[0]; panel(ax, "a", x=-0.22)
both = (u > 0.9) & (v > 0.9)
ax.scatter(u[~both], v[~both], s=6, color=GREY, alpha=.6, lw=0); ax.scatter(u[both], v[both], s=18, color=VERM, lw=0)
ax.axvline(0.9, color=BLACK, lw=0.5, ls="--"); ax.axhline(0.9, color=BLACK, lw=0.5, ls="--")
t = dep[(dep.country == "GB") & (dep.stat == "Kendall tau")].iloc[0]
c9 = dep[(dep.country == "GB") & (dep.stat == "chi (q=0.90)")].iloc[0]
ax.text(0.5, -0.3, f"τ = {t.value:+.3f} (block 95% CI {t.blk_lo:+.2f} to {t.blk_hi:+.2f})\njoint >90th: {int(c9.joint_obs)} observed, {c9.joint_expected_indep:.1f} expected",
        transform=ax.transAxes, va="top", ha="center", fontsize=7)
ax.set_xlabel("Health excess (rank)"); ax.set_ylabel("Grid stress (rank)"); ax.set_title("Joint distribution (England)", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.22)
for ctry, cc, mk, off in (("GB", BLUE, "o", -0.006), ("ES", VERM, "s", 0.006)):
    c = dep[dep.stat.str.startswith("chi") & (dep.country == ctry)].copy(); c["q"] = c.stat.str.extract(r"q=([0-9.]+)").astype(float)
    ax.errorbar(c.q+off, c.value, yerr=[c.value-c.blk_lo, c.blk_hi-c.value], fmt=mk, color=cc, ms=3.5, elinewidth=0.9,
                label=("England" if ctry == "GB" else "Spain") + ", χ(q) (block 95% CI)")
qq = np.array([0.78, 0.97]); ax.plot(qq, 1-qq, color=BLACK, lw=0.8, ls="--", label="independence, χ = 1 − q")
ax.set_xlabel("Quantile q"); ax.set_ylabel("Co-exceedance χ(q)")
ax.set_ylim(-0.02, 0.5); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1); ax.set_title("χ(q) vs independence", loc="left")
ax = axs[2]; panel(ax, "c", x=-0.22)
for k, (m, cc) in enumerate((("climate features + day-ahead surplus", BLUE), ("persistence (day-ahead surplus only)", GREY), ("climate features only", ORANGE))):
    s = gm[gm.model == m].sort_values("lead"); xx = np.arange(3)+(k-1)*0.26
    ax.bar(xx, s.BSS_vs_available_climatology, width=0.24, color=cc, label=m)
    ax.errorbar(xx, s.BSS_vs_available_climatology, yerr=[s.BSS_vs_available_climatology-s.BSS_blk_lo, s.BSS_blk_hi-s.BSS_vs_available_climatology],
                fmt="none", ecolor=BLACK, elinewidth=0.6)
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(["1 d", "3 d", "7 d"])
ax.set_ylabel("Brier skill vs origin climatology"); ax.set_title("Grid red-day marginal", loc="left")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1)
fig.subplots_adjust(wspace=0.45); save(fig, "fig11_dependence.png")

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
ax.legend(fontsize=7, loc="upper left"); ax.set_title("Heat and excess mortality", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.25)
sel = r6[r6["sample"] == "excluding 2020-22 test summers"]
ms = [("Proposed (temperature + calendar)", BLUE), ("Temp-only: weekly Tmax", VERM), ("Temp-only: Tmax + cumulative heat", ORANGE),
      ("Seasonality only", GREEN), ("Proposed + humidity", GREY), ("ORACLE perfect prognosis (proposed + observed target-week Tmax)", BLACK)]
for k, (m, c) in enumerate(ms):
    s = sel[sel.model == m].sort_values("lead_weeks"); xx = np.array([0, 1]) + (k-2.5)*0.1
    ax.errorbar(xx, s.AUPRC, yerr=[s.AUPRC-s.AUPRC_lo, s.AUPRC_hi-s.AUPRC], fmt="o", color=c, ms=3.3, elinewidth=0.8,
                label=m.replace("Temp-only: ", "").replace("ORACLE perfect prognosis (proposed + observed target-week Tmax)", "oracle target-week Tmax").replace(" (temperature + calendar)", ""))
ax.axhline(sel.base.iloc[0], color=BLACK, lw=0.5, ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(["1 week", "2 weeks"])
ax.set_ylim(0, 1); ax.set_ylabel("Average precision (95% CI)"); ax.set_title("Discrimination (excl. 2020-22)", loc="left"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax = axs[2]; panel(ax, "c", x=-0.25)
for comp, c, mk in (("Temp-only: weekly Tmax", VERM, "o"), ("Seasonality only", GREEN, "^")):
    s = tr6[(tr6["sample"] == "excluding 2020-22 test summers") & (tr6.lead_weeks == 1) & (tr6.comparator == comp)]
    ax.errorbar(s.pt + (0.006 if mk == "^" else -0.006), s.dNB, yerr=[s.dNB-s.blk_lo, s.blk_hi-s.dNB], fmt=mk, color=c, ms=3.4, elinewidth=0.9,
                label=f"vs {comp.replace('Temp-only: ', '')}")
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xlabel("Threshold probability p$_t$"); ax.set_ylabel("ΔNB (proposed − comparator)")
ax.set_title("Decision value, 1-week lead", loc="left"); ax.legend(fontsize=7, loc="upper left")
# row 2: decision curves (1 and 2 weeks) and reliability (1 week), as Figs. 5-6 for England
o6 = rd("R6_spain_oof_predictions.csv"); gsp = np.round(np.arange(0.03, 0.41, 0.01), 2)
for j, L in enumerate((1, 2)):
    ax = axs2[1, j]; panel(ax, "de"[j], x=-0.25)
    for m, c, lab in (("Proposed (temperature + calendar)", BLUE, "Proposed"), ("Temp-only: weekly Tmax", VERM, "Weekly Tmax"),
                      ("Seasonality only", GREEN, "Seasonality only")):
        q_ = o6[(o6.model == m) & (o6.lead_weeks == L)].sort_values("monday"); y, p_ = q_.y.values, q_.p.values
        ax.plot(gsp, [nb(y, p_, t) for t in gsp], color=c, lw=1.3 if lab == "Proposed" else 1.0, label=lab)
        if lab == "Proposed":
            bb = np.array([boot_stat(lambda i: nb(y[i], p_[i], t), len(y), B=500, block=BLOCK_ES, dates=pd.to_datetime(q_.monday).values, step_days=7) for t in gsp])
            ax.fill_between(gsp, bb[:, 0], bb[:, 1], color=BLUE, alpha=.10, lw=0)
    base = y.mean(); ax.plot(gsp, base-(1-base)*gsp/(1-gsp), color=GREY, ls="--", lw=0.9, label="Treat all")
    ax.axhline(0, color=BLACK, lw=0.6, label="Treat none"); ax.axvline(0.10, color=GREY, lw=0.5, ls=":")
    ax.set_xlim(0.03, 0.40); ax.set_ylim(-0.05, 0.25); ax.set_xlabel("Threshold probability p$_t$"); ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curves, {L}-week lead", loc="left")
    if j == 0: ax.legend(fontsize=7, loc="upper right")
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
        ha="left", va="top", fontsize=7)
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
    ax.text(0.83, i, f"{r.gpd_xi:+.2f}", va="center", fontsize=7, color=VERM if r.gpd_xi > 0 else GREY)
ax.text(0.83, len(mc)-0.2, "GPD ξ", ha="center", fontsize=7, weight="bold")
ax.set_yticks(yy); ax.set_yticklabels(mc.country); ax.axvline(0, color=BLACK, lw=0.6); ax.set_xlim(-0.3, 0.9)
ax.set_xlabel("Summer heat-excess mortality correlation r (95% CI; weekly, 2015-2024, pandemic years excluded)")
ax.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="significant after Benjamini-Hochberg (q = 0.05)"),
                   plt.Line2D([], [], color=GREY, lw=2, label="not significant")], loc="upper left", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7, frameon=False)
save(fig, "fig13_multicountry.png")

# ---------------------------------------------------------------------------
# Fig 13 secondary analyses
# ---------------------------------------------------------------------------
hum = rd("R7_humidity_incremental.csv"); reg = pd.read_csv(os.path.join(RES, "phase9_regional_coupling.csv")).sort_values("rho_region_matched")
eq = pd.read_csv(os.path.join(RES, "phase6_equity_by_decile.csv"))
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1]))
ax = axs[0]; panel(ax, "a", x=-0.3)
ax.errorbar([0, 1, 2], hum.dAUPRC, yerr=[hum.dAUPRC-hum.lo, hum.hi-hum.dAUPRC], fmt="o", color=BLUE, ms=3.5, elinewidth=1.6, capsize=0)  # iid
ax.errorbar([0, 1, 2], hum.dAUPRC, yerr=[hum.dAUPRC-hum.blk_lo, hum.blk_hi-hum.dAUPRC], fmt="none", ecolor=BLUE, elinewidth=0.6, alpha=.6)
ax.axhline(0, color=BLACK, lw=0.6); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 d", "3 d", "7 d"]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("ΔAP (+ humidity − dry-bulb)"); ax.set_title("Humidity", loc="left")
ax = axs[1]; panel(ax, "b", x=-0.45)
ax.barh(np.arange(len(reg)), reg.rho_region_matched, color=np.where(reg.rho_region_matched > 0, VERM, SKY), height=0.6, label="region-matched")
ax.plot(reg.rho_national_CET, np.arange(len(reg)), "|", color=BLACK, ms=7, mew=1.2, label="national CET")
ax.set_yticks(np.arange(len(reg))); ax.set_yticklabels(reg.region, fontsize=7); ax.axvline(0, color=BLACK, lw=0.6)
ax.set_xlabel("Within-summer heat-ED correlation"); ax.set_title("Regional exposure", loc="left"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax = axs[2]; panel(ax, "c", x=-0.32)
from scipy.stats import spearmanr
rr = spearmanr(eq.decile, eq.heat_slope)
ax.plot(eq.decile, eq.heat_slope*1000, "o-", color=PURPLE, ms=3.5, lw=1); ax.axhline(0, color=BLACK, lw=0.6)
ax.set_xlabel("IMD decile (1 = most deprived)"); ax.set_ylabel("Heat-mortality slope (×10$^{-3}$)")
ax.text(0.25, 0.86, f"Spearman ρ = {rr[0]:+.2f}, p = {rr[1]:.2f}", transform=ax.transAxes, fontsize=7)
ax.set_title("Deprivation (England)", loc="left"); ax.set_xticks(range(1, 11))
fig.subplots_adjust(wspace=0.75); save(fig, "fig12_secondary.png")

# ---------------------------------------------------------------------------
# Fig 14 2026 hold-out scored with frozen models
# ---------------------------------------------------------------------------
hd = rd("R10_holdout_design.csv"); hp = rd("R10_holdout_predictions.csv"); hn = rd("R10_holdout_netbenefit.csv")
cnt = pd.read_csv(os.path.join(ROOT, "data", "holdout_2026", "ed_heat_count.csv"), parse_dates=["date"])
bas = pd.read_csv(os.path.join(ROOT, "data", "holdout_2026", "ed_heat_baseline.csv"), parse_dates=["date"])
ho = cnt.merge(bas, on="date"); ho = ho[(ho.date >= "2026-06-29") & (ho.date <= "2026-09-30")]
ho["exc"] = ho.ed_heat_count - ho.ed_heat_baseline; thr_h = hd.threshold.iloc[0]
fig = plt.figure(figsize=(W2, 3.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=1.05)
ax = fig.add_subplot(gs[0]); panel(ax, "a", x=-0.12)
ax.bar(ho.date, ho.exc.clip(upper=40), width=1.0, color=np.where(ho.exc >= thr_h, VERM, LGREY))
ax.axhline(thr_h, color=BLACK, lw=0.6, ls="--"); ax.text(ho.date.min(), thr_h+1.2, f"frozen threshold {thr_h:.1f}", fontsize=7)
ax2 = ax.twinx()
for m, cc in (("Proposed (full, C=0.5)", BLUE), ("Temp-only: lagged Tmax", VERM), ("Seasonality only (sin/cos day-of-year)", GREEN)):
    q_ = hp[(hp.model == m) & (hp.lead == 7)].copy(); q_["t"] = pd.to_datetime(q_.date) + pd.Timedelta(days=7)
    ax2.plot(q_.t, q_.p, color=cc, lw=1.0, label=LAB.get(m, m).replace(" (as submitted)", ""))
ax2.axhline(0.10, color=GREY, lw=0.5, ls=":"); ax2.set_ylim(0, 1); ax2.set_ylabel("7-day alert probability")
ax2.spines["right"].set_visible(True)
ax.set_ylim(-6, 42); ax.set_ylabel("ED excess (count; truncated at 40)"); ax.set_title("Hold-out 2026 (information cutoff 29 June)", loc="left")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.tick_params(axis="x", labelsize=7)
ax2.legend(loc="upper right", fontsize=7)
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.62, y=1.07)
lab_c = {"Temp-only: lagged Tmax": "vs lagged Tmax", "Seasonality only (sin/cos day-of-year)": "vs seasonality only", "Alert every day": "vs alert every day"}
rows_ = []
for L in (1, 3, 7):
    for k, lab in lab_c.items():
        rows_.append((L, k, lab))
for i, (L, k, lab) in enumerate(rows_):
    r = hn[(hn.lead == L) & (hn.comparator == k)].iloc[0]; y = len(rows_)-i
    cc = {"vs lagged Tmax": VERM, "vs seasonality only": GREEN, "vs alert every day": GREY}[lab]
    ax.plot([r.blk_lo, r.blk_hi], [y, y], color=cc, lw=2.0 if L == 7 else 1.2, solid_capstyle="butt")
    ax.plot(r.dNB, y, "o", color="white" if L != 7 else cc, mec=cc, ms=4)
ax.set_yticks(range(len(rows_), 0, -1)); ax.set_yticklabels([f"{L} d, {lab}" for L, _, lab in rows_], fontsize=7)
ax.axvline(0, color=BLACK, lw=0.6); ax.set_xlabel("ΔNB, proposed minus comparator\n(14-day block 95% CI)")
ax.set_title("Pre-specified contrasts (7 d primary)", loc="left")
save(fig, "fig14_holdout.png")

# ---------------------------------------------------------------------------
# Graphical abstract (Elsevier: >= 1328 x 531 px, readable at 13 x 5 cm)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13.28, 5.31)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 133); ax.set_ylim(0, 53); ax.axis("off")
box(ax, 1, 4, 30, 45, "", "#F2F2F2", ec=GREY)
ax.text(16, 45, "Open data, two case studies", ha="center", weight="bold", fontsize=15)
ax.text(16, 36, "England\n233 warm-season days\n+ 2026 hold-out season", ha="center", fontsize=12.5, color=BLUE, linespacing=1.3)
ax.text(16, 21, "Spain\n9 test summers\n(6 in primary analysis)\nweekly mortality", ha="center", fontsize=12.5, color=VERM, linespacing=1.3)
ax.text(16, 8, "+ archived weather forecasts", ha="center", fontsize=11.5, color="#404040")
arr(ax, (31.5, 26.5), (36.5, 26.5), lw=2.4)
box(ax, 37, 4, 30, 45, "", "#F2F2F2", ec=GREY)
ax.text(52, 45, "Origin-fixed evaluation", ha="center", weight="bold", fontsize=15)
for i, t in enumerate(["threshold, fit, tuning,\ncalibration: only outcomes\npublished before origin\n(7-day delay)", "p$_t$ = 0.10 fixed;\nnet benefit",
                       "temperature alerts with\nand without forecasts,\nGAM, DLNM, boosting, LSTM", "Models fitted to June 2026,\nscored on the rest of\nthe 2026 warm season"]):
    ax.text(52, 36-i*9.2, t, ha="center", va="center", fontsize=11.5, linespacing=1.2)
arr(ax, (67.5, 26.5), (72.5, 26.5), lw=2.4)
box(ax, 73, 4, 59, 45, "", "#F2F2F2", ec=GREY)
ax.text(102.5, 45, "7-day net-benefit difference", ha="center", weight="bold", fontsize=15)
ax2 = fig.add_axes([0.655, 0.2, 0.13, 0.56])
d7 = dnb[dnb.lead == 7].set_index("comparator"); c3_ = rd("R3_contrasts.csv"); c3_ = c3_[c3_.lead == 7].set_index("contrast")
h10 = rd("R10_holdout_netbenefit.csv"); h10 = h10[h10.lead == 7].set_index("comparator")
vals = [("vs lagged Tmax", d7.loc["Temp-only: lagged Tmax"], BLUE), ("vs seasonality", d7.loc["Seasonality only (sin/cos day-of-year)"], GREEN),
        ("vs GAM-style", d7.loc["GAM-style spline logistic"], PURPLE),
        ("vs forecast alert*", c3_.loc["[proposed + archived forecast] minus [lagged Tmax + archived forecast]"], ORANGE),
        ("2026: vs lagged Tmax", h10.loc["Temp-only: lagged Tmax"], BLACK)]
for i, (l, r, c) in enumerate(vals):
    y = len(vals)-i
    ax2.plot([r.blk_lo, r.blk_hi], [y, y], color=c, lw=3, solid_capstyle="butt"); ax2.plot(r.dNB, y, "o", color="white", mec=c, ms=6, mew=1.5)
ax2.axvline(0, color=BLACK, lw=0.8); ax2.set_yticks(range(len(vals), 0, -1)); ax2.set_yticklabels([v[0] for v in vals], fontsize=10.5)
ax2.set_xlabel("ΔNB, block 95% CI\n(*both given archived forecasts)", fontsize=10.5); ax2.tick_params(labelsize=10)
r_t = d7.loc["Temp-only: lagged Tmax"]; r_f = c3_.loc["[proposed + archived forecast] minus [lagged Tmax + archived forecast]"]
ax.text(120.5, 39, f"Higher net benefit than\nlagged-Tmax alerts (+{r_t.dNB:.3f})", ha="center", fontsize=11.5, color=BLUE, linespacing=1.2)
ax.text(120.5, 29.5, f"...but gains over seasonality,\nGAM and a forecast-driven\nalert are small (≤ +{max(d7.loc['Seasonality only (sin/cos day-of-year)'].dNB, r_f.dNB):.3f})", ha="center", fontsize=11.5, color="#A35A00", linespacing=1.2)
ax.text(120.5, 18.5, "2026 hold-out: same\ndirection, inconclusive", ha="center", fontsize=11.5, color=BLACK, linespacing=1.2)
ax.text(120.5, 9, "Spain: small differences,\nsign not consistent", ha="center", fontsize=11.5, color="#B84D00", linespacing=1.2)
fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=600); plt.close(fig); print("wrote graphical_abstract.png")
