"""Build the methodology figures for the F4 manuscript (Stage 4).

Four schematics that need no data (data-provenance/observation flow, rolling-origin
CV, foundation-model fair-test design, feature-construction timeline) plus three
data-driven method figures read straight from the existing results CSVs
(fair-test AUPRC by lead, feature ablation + per-fold instability, model diagnostics).

Publication quality, Okabe-Ito colourblind-safe palette, 300 DPI.
Run: python build_methods_figures.py  ->  results/fig_*.png
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito
ORANGE="#E69F00"; SKY="#56B4E9"; GREEN="#009E73"; YELLOW="#F0E442"
BLUE="#0072B2"; VERM="#D55E00"; PURPLE="#CC79A7"; GREY="#4D4D4D"; LGREY="#BDBDBD"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

def box(ax, x, y, w, h, text, fc, ec=None, tc="white", fs=10, bold=True, alpha=1.0):
    ec = ec or fc
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                       linewidth=1.4, edgecolor=ec, facecolor=fc, alpha=alpha, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=tc, fontsize=fs,
            weight="bold" if bold else "normal")
    return (x + w/2, y + h/2)

def arrow(ax, xy1, xy2, color=GREY, lw=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=15,
                                 lw=lw, color=color, shrinkA=5, shrinkB=5))

def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    print("wrote", name, "|", round(os.path.getsize(p)/1024, 1), "KB")

# ============================================================================
# FIG (data provenance & observation flow) — STROBE-style
# ============================================================================
fig, ax = plt.subplots(figsize=(9.5, 8.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.text(50, 98, "Data provenance and observation flow", ha="center", fontsize=13.5, weight="bold")

# GB column
ax.text(28, 92.5, "Great Britain (primary, daily)", ha="center", fontsize=10.8, weight="bold", color=BLUE)
srcs = ["HadCET\ntemperature", "NESO demand\n+ margin", "UKHSA ED\nsurveillance", "Carbon\nintensity"]
for i, s in enumerate(srcs):
    box(ax, 1 + i*14, 84, 12.5, 6.5, s, BLUE, fs=7.4)
merged = box(ax, 8, 72, 40, 6.5, "Merged daily panel\n92,977 rows (all history)", GREY, fs=8.8)
for i in range(4): arrow(ax, (7.2 + i*14, 84), (28, 78.6), lw=1.2)
f1 = box(ax, 8, 60.5, 40, 6.8, "Restrict to daily health series\n(begins 7 Jul 2024)  →  warm seasons 2024–2026", ORANGE, tc="black", fs=8.2)
arrow(ax, (28, 72), (28, 67.3))
ax.text(51, 69.4, "excluded: no health\nsurveillance before 2024", ha="left", va="center", fontsize=7.4, color=GREY, style="italic")
f2 = box(ax, 8, 49, 40, 6.8, "Restrict to warm season (Jun–Sep)\nand complete cases", ORANGE, tc="black", fs=8.2)
arrow(ax, (28, 60.5), (28, 55.8))
f3 = box(ax, 8, 36.5, 40, 8.5, "Modelling set\n233 warm-season days\n24 health red days (base rate ≈ 0.10)", GREEN, fs=9)
arrow(ax, (28, 49), (28, 45))
ax.text(51, 41, "rare-event\nregime", ha="left", va="center", fontsize=7.6, color=GREEN, style="italic")

# Spain column
ax.text(78, 92.5, "Spain (concordance, weekly)", ha="center", fontsize=10.8, weight="bold", color=VERM)
for i, s in enumerate(["Eurostat\nweekly deaths", "REE\ndemand", "ERA5\nheat"]):
    box(ax, 61 + i*13.0, 84, 11.5, 6.5, s, VERM, fs=7.6)
sm = box(ax, 62, 72, 34, 6.5, "Weekly series 2015–2026\n590 weeks", GREY, fs=8.8)
for i in range(3): arrow(ax, (66.7 + i*13.0, 84), (79, 78.6), lw=1.2)
sb = box(ax, 62, 60.5, 34, 6.8, "Serfling baseline; exclude\n2020–2022 pandemic years", ORANGE, tc="black", fs=8.2)
arrow(ax, (79, 72), (79, 67.3))
ss = box(ax, 62, 49, 34, 6.8, "Summer weeks (Jun–Sep)\n192 weeks (~11 summers)", GREEN, fs=8.6)
arrow(ax, (79, 60.5), (79, 55.8))

# convergence to analyses
an = box(ax, 14, 22, 72, 8,
         "Leakage-controlled analysis (Section 3)\nforecasting · attribution · tails · dependence · calibration", PURPLE, fs=8.8)
arrow(ax, (28, 36.5), (42, 30), color=GREEN, lw=1.6)
arrow(ax, (79, 49), (58, 30), color=GREEN, lw=1.6)
ax.text(50, 15.5, "Great Britain supplies daily resolution and lead-time structure;\nSpain supplies statistical power and a contrasting climate.",
        ha="center", fontsize=8.6, color=GREY, style="italic")
save(fig, "fig_data_flow.png")

# ============================================================================
# FIG (rolling-origin cross-validation schematic)
# ============================================================================
fig, ax = plt.subplots(figsize=(10.5, 5.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
ax.text(50, 50, "Expanding-window rolling-origin cross-validation with a 7-day embargo",
        ha="center", fontsize=13, weight="bold")
y0 = 8; rowh = 6.8
for k in range(5):
    y = y0 + (4-k)*rowh
    trw = 14 + k*11
    ax.add_patch(Rectangle((6, y), trw, 4.4, facecolor=GREEN, edgecolor="none", alpha=0.85))
    ax.text(6 + trw/2, y + 2.2, "train (past)", ha="center", va="center", fontsize=7.6, color="white", weight="bold")
    ax.add_patch(Rectangle((6+trw, y), 4.5, 4.4, facecolor="white", edgecolor=GREY, hatch="////", lw=0.7))
    ax.add_patch(Rectangle((10.5+trw, y), 12, 4.4, facecolor=VERM, edgecolor="none", alpha=0.9))
    ax.text(16.5+trw, y + 2.2, "test", ha="center", va="center", fontsize=7.6, color="white", weight="bold")
    ax.text(3.5, y + 2.2, f"fold {k+1}", ha="right", va="center", fontsize=8.4, color=GREY)
ax.annotate("", xy=(92, 6.2), xytext=(6, 6.2), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
ax.text(92, 4.3, "calendar time", ha="right", fontsize=8.6, color=GREY)
# legend
lx = 70
ax.add_patch(Rectangle((lx, 44), 2.4, 2.0, facecolor=GREEN, alpha=0.85)); ax.text(lx+3.2, 45, "training window (expands each fold)", fontsize=8, va="center")
ax.add_patch(Rectangle((lx, 40.8), 2.4, 2.0, facecolor="white", edgecolor=GREY, hatch="////", lw=0.7)); ax.text(lx+3.2, 41.8, "7-day embargo (no leakage across the gap)", fontsize=8, va="center")
ax.add_patch(Rectangle((lx, 37.6), 2.4, 2.0, facecolor=VERM, alpha=0.9)); ax.text(lx+3.2, 38.6, "test block, leads L = 1 / 3 / 7 days", fontsize=8, va="center")
ax.text(50, 1.4, "Out-of-fold predictions are pooled across the five folds before scoring; every preprocessing step is fit inside the training window only.",
        ha="center", fontsize=8.2, color=GREY, style="italic")
save(fig, "fig_cv_schematic.png")

# ============================================================================
# FIG (foundation-model fair-test design)
# ============================================================================
fig, ax = plt.subplots(figsize=(10.5, 6.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
ax.text(50, 54, "Foundation-model fair test: four inputs, identical rows and folds", ha="center", fontsize=13, weight="bold")
# inputs
box(ax, 3, 44, 26, 7, "Engineered heat features\n(17 leakage-safe covariates)", ORANGE, tc="black", fs=8.2)
enc = box(ax, 3, 30, 26, 8, "Chronos-Bolt encoder\n(frozen, zero-shot)\n14-day window → embedding", BLUE, fs=7.9)
ax.text(16, 26.5, "no fine-tuning · no gradient updates", ha="center", fontsize=7.6, color=GREY, style="italic")
# four configs
cfgs = [("A", "features only", ORANGE, "black"),
        ("B", "embedding only", BLUE, "white"),
        ("C", "embedding + features", PURPLE, "white"),
        ("D", "PCA-embedding(5) + features", GREEN, "white")]
for i, (tag, lab, col, tc) in enumerate(cfgs):
    y = 44 - i*9.4
    box(ax, 40, y, 30, 7, f"{tag}.  {lab}", col, tc=tc, fs=8.0)
    arrow(ax, (70, y+3.5), (74, 28), color=LGREY, lw=1.0)
arrow(ax, (29.5, 47.5), (40, 47.5), color=ORANGE, lw=1.4)
arrow(ax, (29.5, 34), (40, 25.5), color=BLUE, lw=1.4)
# shared head + rule
box(ax, 74, 24, 24, 8, "Same light head\nL2-logistic (C = 0.5)\nsame rolling-origin folds", GREY, fs=8.2)
box(ax, 63, 6, 34, 9,
    "Pre-set decision rule\nencoder 'adds value' only if an embedding\nmodel's lower 95% CI clears the\nfeatures-only point estimate", VERM, fs=8.0)
arrow(ax, (86, 24), (86, 15), color=VERM, lw=1.6)
ax.text(28, 12, "Designed to give the encoder\nits best chance, not its worst:\nit is handed the features,\nthen a combined input,\nthen relieved of its\ndimensionality handicap.",
        ha="center", va="center", fontsize=8.2, color=GREY, style="italic")
save(fig, "fig_fairtest_design.png")

# ============================================================================
# FIG (feature-construction timeline)
# ============================================================================
fig, ax = plt.subplots(figsize=(10.5, 4.8))
ax.set_xlim(-9, 8); ax.set_ylim(0, 10); ax.axis("off")
ax.text(-0.5, 9.4, "Features are built only from information available at the forecast origin t",
        ha="center", fontsize=12.5, weight="bold")
# timeline axis
ax.annotate("", xy=(7.5, 2), xytext=(-8.5, 2), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
for d in range(-7, 8):
    ax.plot([d, d], [1.85, 2.15], color=GREY, lw=0.8)
ax.axvline(0, color=BLUE, lw=1.6)
ax.text(0, 1.2, "t (origin)", ha="center", color=BLUE, fontsize=9, weight="bold")
for L in (1, 3, 7):
    ax.plot(L, 2, "o", color=VERM, ms=7)
    ax.text(L, 1.2, f"t+{L}", ha="center", color=VERM, fontsize=8.2)
ax.text(3.0, 2.9, "forecast targets  R(t+L)", ha="left", color=VERM, fontsize=8.4)
# windows (past only); coloured bar shows the look-back window, label sits to the right
def span(y, x0, col, lab):
    ax.add_patch(Rectangle((x0, y-0.30), -x0, 0.60, facecolor=col, alpha=0.9, edgecolor="none"))
    ax.plot([0, 0.35], [y, y], color=col, lw=1.2)
    ax.text(0.5, y, lab, ha="left", va="center", fontsize=8.0, color="black", weight="bold")
span(4.0, -7, ORANGE, "lagged temperature & heat-degree (1/2/3/7 d)")
span(5.0, -3, GREEN, "3-day cumulative heat")
span(6.0, -7, GREEN, "7-day cumulative heat")
span(7.0, -3, PURPLE, "heatwave flag (≥3 d ≥ 25 °C)")
span(8.0, -7, SKY, "seasonal harmonics (day-of-year)")
ax.text(-8.4, 0.4, "past (known at t)", ha="left", color=GREEN, fontsize=8.4, weight="bold")
ax.text(7.4, 0.4, "future (predicted)", ha="right", color=VERM, fontsize=8.4, weight="bold")
ax.axvspan(-8.5, 0, ymin=0.0, ymax=1.0, color=GREEN, alpha=0.04)
save(fig, "fig_feature_timeline.png")

# ============================================================================
# FIG (foundation-model fair-test AUPRC by lead) — from phase3_fairtest_full.csv
# ============================================================================
ft = pd.read_csv(os.path.join(OUT, "phase3_fairtest_full.csv"))
leads = ft["lead"].astype(int).tolist()
x = np.arange(len(leads)); w = 0.2
fig, ax = plt.subplots(figsize=(8.2, 5.0))
A = ft["A_features"].values; A_lo = ft["A_lo"].values; A_hi = ft["A_hi"].values
D = ft["D_pca_emb_feat"].values; D_lo = ft["D_lo"].values; D_hi = ft["D_hi"].values
B = ft["B_emb"].values; C = ft["C_emb_feat"].values
ax.bar(x-1.5*w, A, w, color=ORANGE, label="A: features", yerr=[A-A_lo, A_hi-A], capsize=3, ecolor=GREY)
ax.bar(x-0.5*w, B, w, color=BLUE, label="B: embedding")
ax.bar(x+0.5*w, C, w, color=PURPLE, label="C: embedding + features")
ax.bar(x+1.5*w, D, w, color=GREEN, label="D: PCA-embedding + features", yerr=[D-D_lo, D_hi-D], capsize=3, ecolor=GREY)
ax.axhline(0.11, color=GREY, ls=":", lw=1.1); ax.text(len(leads)-0.5, 0.12, "base rate ≈ 0.11", ha="right", fontsize=8, color=GREY)
ax.set_xticks(x); ax.set_xticklabels([f"{l}-day lead" for l in leads])
ax.set_ylabel("AUPRC (pooled out-of-fold)"); ax.set_ylim(0, 0.85)
ax.set_title("Foundation-model fair test: the embedding never clears features-alone")
ax.legend(fontsize=8.4, loc="upper right", framealpha=0.9)
for xi, a in zip(x-1.5*w, A): ax.text(xi, a+0.01, f"{a:.2f}", ha="center", fontsize=7.4)
for xi, d in zip(x+1.5*w, D): ax.text(xi, d+0.01, f"{d:.2f}", ha="center", fontsize=7.4)
plt.tight_layout(); save(fig, "fig_fairtest_auprc.png")

# ============================================================================
# FIG (ablation + per-fold instability) — from phase_ablation.csv, phase_fold_diagnostics.csv
# ============================================================================
abl = pd.read_csv(os.path.join(OUT, "phase_ablation.csv"))
fd = pd.read_csv(os.path.join(OUT, "phase_fold_diagnostics.csv"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
# left: ablation
axl = axes[0]
labels = ["temp lags\n(4)", "+ cumulative\n(6)", "+ seasonality\n(8)", "full\n(17)"]
xa = np.arange(len(abl)); wa = 0.26
axl.bar(xa-wa, abl["AUPRC_L1"], wa, color=ORANGE, label="L=1")
axl.bar(xa, abl["AUPRC_L3"], wa, color=GREEN, label="L=3")
axl.bar(xa+wa, abl["AUPRC_L7"], wa, color=BLUE, label="L=7")
axl.set_xticks(xa); axl.set_xticklabels(labels, fontsize=8.2)
axl.set_ylabel("AUPRC"); axl.set_title("(a) Feature-group ablation")
axl.legend(fontsize=8.2, title="lead")
for xi, v in zip(xa-wa, abl["AUPRC_L1"]): axl.text(xi, v+0.01, f"{v:.2f}", ha="center", fontsize=6.8)
# right: per-fold strip
axr = axes[1]
lead_colors = {1: ORANGE, 3: GREEN, 7: BLUE}
for lead in [1, 3, 7]:
    d = fd[(fd["lead"] == lead)].dropna(subset=["AUPRC"])
    jitter = {1: -0.12, 3: 0.0, 7: 0.12}[lead]
    axr.scatter(np.full(len(d), lead) + jitter, d["AUPRC"], s=60, color=lead_colors[lead],
                edgecolor="black", linewidth=0.5, zorder=3, label=f"L={lead}")
    axr.plot([lead-0.2, lead+0.2], [d["AUPRC"].mean()]*2, color=GREY, lw=2)
axr.set_xticks([1, 3, 7]); axr.set_xticklabels(["1-day", "3-day", "7-day"])
axr.set_ylabel("per-fold AUPRC"); axr.set_ylim(0, 1.05)
axr.set_title("(b) Per-fold instability (one fold has 0 events)")
axr.text(4.2, 0.05, "grey bar = mean of\nevent-bearing folds", fontsize=7.6, color=GREY)
plt.tight_layout(); save(fig, "fig_ablation_perfold.png")

# ============================================================================
# FIG (model diagnostics: calibration, grid skill, DLNM) — three panels
# ============================================================================
cal = pd.read_csv(os.path.join(OUT, "phase5b_calibration.csv"))
gs = pd.read_csv(os.path.join(OUT, "phase2b_grid_skill.csv"))
dl = pd.read_csv(os.path.join(OUT, "phase_dlnm_benchmark.csv"))
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
# (a) calibration slope/intercept
a0 = axes[0]; xl = np.arange(len(cal)); wc = 0.34
a0.bar(xl-wc/2, cal["cal_slope"], wc, color=BLUE, label="slope (ideal 1)")
a0.bar(xl+wc/2, cal["cal_intercept"], wc, color=ORANGE, label="intercept (ideal 0)")
a0.axhline(1, color=BLUE, ls=":", lw=1); a0.axhline(0, color=ORANGE, ls=":", lw=1)
a0.set_xticks(xl); a0.set_xticklabels([f"{int(l)}-day" for l in cal["lead"]])
a0.set_title("(a) Calibration"); a0.legend(fontsize=7.8)
# (b) grid skill
a1 = axes[1]; xg = np.arange(len(gs))
cols = [GREEN if v > 0 else VERM for v in gs["skill_vs_persist"]]
a1.bar(xg, gs["skill_vs_persist"], 0.5, color=cols)
a1.axhline(0, color=GREY, lw=1)
a1.set_xticks(xg); a1.set_xticklabels([f"{int(l)}-day" for l in gs["lead"]])
a1.set_ylabel("skill vs persistence"); a1.set_title("(b) Grid peak-demand skill")
for xi, v in zip(xg, gs["skill_vs_persist"]): a1.text(xi, v + (0.03 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", fontsize=8)
# (c) DLNM vs our model
a2 = axes[2]; xd = np.arange(len(dl)); wd = 0.36
a2.bar(xd-wd/2, dl["AUPRC_our_model"], wd, color=BLUE, label="engineered")
a2.bar(xd+wd/2, dl["AUPRC_DLNM_style"], wd, color=PURPLE, label="DLNM-style")
a2.set_xticks(xd); a2.set_xticklabels([f"{int(l)}-day" for l in dl["lead"]])
a2.set_ylabel("AUPRC"); a2.set_title("(c) Vs DLNM benchmark"); a2.legend(fontsize=7.8)
plt.tight_layout(); save(fig, "fig_model_diagnostics.png")

# ============================================================================
# FIG (net-benefit advantage over the temperature rule, by lead) — phase5_alerts.csv
# ============================================================================
nb = pd.read_csv(os.path.join(OUT, "phase5_alerts.csv"))
nb = nb.sort_values("lead")
fig, ax = plt.subplots(figsize=(7.2, 4.8))
xnb = np.arange(len(nb))
dv = nb["dNB"].values; lo = nb["ci_lo"].values; hi = nb["ci_hi"].values
sig = lo > 0
cols = [GREEN if s else GREY for s in sig]
ax.bar(xnb, dv, 0.5, color=cols, zorder=2)
ax.errorbar(xnb, dv, yerr=[dv - lo, hi - dv], fmt="none", ecolor="black", capsize=5, lw=1.3, zorder=3)
ax.axhline(0, color=GREY, lw=1.2)
for xi, v, l, h in zip(xnb, dv, lo, hi):
    ax.text(xi, h + 0.006, f"{v:+.3f}", ha="center", fontsize=8.6, weight="bold")
    ax.text(xi, -0.028, "significant" if l > 0 else "n.s.", ha="center", fontsize=8,
            color=(GREEN if l > 0 else GREY))
ax.set_xticks(xnb); ax.set_xticklabels([f"{int(l)}-day lead" for l in nb["lead"]])
ax.set_ylabel("Δ net benefit (model − temperature rule)")
ax.set_ylim(-0.04, 0.16)
ax.set_title("Decision-curve advantage over the temperature rule grows with lead time")
plt.tight_layout(); save(fig, "fig_netbenefit_by_lead.png")

print("done.")
