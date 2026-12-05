"""Build the graphical abstract (Figure 1) and study-design schematic (Figure 2)
for the F4 manuscript. Publication quality, Okabe-Ito colorblind-safe palette, 300 DPI.
Exact numbers are taken from the reproducible results and hard-coded as labels.
Run: python build_figures.py  ->  results/fig_graphical_abstract.png, results/fig_study_design.png
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito
ORANGE="#E69F00"; SKY="#56B4E9"; GREEN="#009E73"; YELLOW="#F0E442"
BLUE="#0072B2"; VERM="#D55E00"; PURPLE="#CC79A7"; GREY="#4D4D4D"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})

def box(ax, x, y, w, h, text, fc, ec=None, tc="white", fs=10, bold=True, alpha=1.0):
    ec = ec or fc
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       linewidth=1.4, edgecolor=ec, facecolor=fc, alpha=alpha, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", color=tc, fontsize=fs,
            weight="bold" if bold else "normal", wrap=True)
    return (x+w/2, y+h/2)

def arrow(ax, xy1, xy2, color=GREY, lw=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=16,
                                 lw=lw, color=color, shrinkA=6, shrinkB=6))

# ============ FIGURE 1 — GRAPHICAL ABSTRACT ============
fig, ax = plt.subplots(figsize=(11.5, 5.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
ax.text(50, 44.2, "Coupled heat–health–power early warning on open data",
        ha="center", va="center", fontsize=13.5, weight="bold", color="black")

# shared drivers
d = box(ax, 2, 19, 19, 10,
        "Shared climate\ndrivers\n\ntemperature +\n3-day cumulative heat", BLUE, fs=9)
# two heads
h_health = box(ax, 25, 30, 21, 8, "Health alert\n(heat-illness ED excess)", VERM, fs=9.5)
h_grid   = box(ax, 25, 11, 21, 8, "Grid stress\n(demand / margin)", SKY, tc="black", fs=9.5)
arrow(ax, (21, 26.5), (25, 34)); arrow(ax, (21, 21.5), (25, 15))
# honest evaluation
ev = box(ax, 48.5, 17, 16, 14.5,
         "Honest evaluation\n\nrolling-origin CV\ncalibration\ndecision curves\nbootstrap CIs", GREEN, fs=9)
arrow(ax, (46, 34), (48.5, 28.5)); arrow(ax, (46, 15), (48.5, 20))

# findings panel
ax.add_patch(Rectangle((66.5, 5.5), 31.5, 34, facecolor="#F5F5F5", edgecolor=GREY, lw=1.2))
ax.text(82.25, 37.6, "Key findings", ha="center", fontsize=11, weight="bold", color="black")
findings = [
    ("Specialisation beats scale",
     "foundation model 0.28 vs features 0.31\n(AUPRC, 7-day lead)", VERM),
    ("Beats a temperature-only alert",
     "ΔNB +0.092 (95% CI 0.050–0.138)\nat 7-day lead", GREEN),
    ("Health & grid near-independent",
     "Kendall τ = −0.001\n(common cause, not co-timing)", BLUE),
    ("Humidity adds no value",
     "dry-bulb cumulative heat\nis sufficient", SKY),
    ("Generalises across Europe",
     "heat drives mortality in 12 of 14\ncountries; Spain 4 of 5 claims", PURPLE),
]
fy = 32.4
for ftitle, fval, fcol in findings:
    ax.add_patch(Rectangle((68, fy+0.6), 2.6, 2.6, facecolor=fcol, edgecolor="none"))
    ax.text(71.6, fy+3.4, ftitle, ha="left", va="top", fontsize=9.0, weight="bold", color="black")
    ax.text(71.6, fy+1.6, fval, ha="left", va="top", fontsize=8.2, color=GREY)
    fy -= 6.4
arrow(ax, (64.5, 24.5), (66.5, 23.5), lw=2.2)

fig.tight_layout()
p1 = os.path.join(OUT, "fig_graphical_abstract.png")
fig.savefig(p1, dpi=300, bbox_inches="tight"); plt.close(fig)

# ============ FIGURE 2 — STUDY DESIGN / LEAKAGE-HONEST PIPELINE ============
fig, ax = plt.subplots(figsize=(11.5, 6.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
ax.text(50, 58, "Study design and leakage-controlled evaluation", ha="center", fontsize=13.5, weight="bold")

# 1 data
ax.text(15, 53.5, "1. Open data (live fetch, no credentials)", ha="center", fontsize=10.5, weight="bold", color=BLUE)
for i,(t) in enumerate(["HadCET\ntemperature","NESO demand\n+ margin","UKHSA ED\nsurveillance","ONS mortality\nby IMD decile"]):
    box(ax, 1+ i*12.3, 45, 11, 6.2, t, BLUE, fs=8.4)
merged = box(ax, 10, 36.5, 33, 5.6, "Merged daily panel: 92,977 rows\nwarm-season set: 233 rows (24 red days)", GREY, fs=8.6)
for i in range(4): arrow(ax, (6.5+i*12.3, 45), (26.5, 42.2), lw=1.4)

# 2 features
ax.text(70, 53.5, "2. Features known at time t (no leakage)", ha="center", fontsize=10.5, weight="bold", color=ORANGE)
box(ax, 52, 44, 44, 7.5,
    "lagged temperature & heat-degree (1/2/3/7 d)\n3- and 7-day cumulative heat  ·  heatwave flag\nseasonal harmonics  —  no same-day target info",
    ORANGE, tc="black", fs=8.8)
arrow(ax, (43, 39.3), (52, 46), color=ORANGE, lw=1.8)

# 3 rolling-origin CV timeline
ax.text(29, 32, "3. Rolling-origin cross-validation (expanding window, 7-day embargo)", ha="center", fontsize=10.5, weight="bold", color=GREEN)
y0=20.5
for k in range(4):
    trw = 10 + k*13
    ax.add_patch(Rectangle((6, y0+k*2.7), trw, 2.0, facecolor=GREEN, edgecolor="none", alpha=0.85))
    ax.add_patch(Rectangle((6+trw, y0+k*2.7), 2.2, 2.0, facecolor="white", edgecolor=GREY, hatch="////", lw=0.6))  # embargo
    ax.add_patch(Rectangle((8.2+trw, y0+k*2.7), 5.5, 2.0, facecolor=VERM, edgecolor="none", alpha=0.9))            # test
ax.text(6, y0-1.6, "time →", ha="left", fontsize=8.5, color=GREY)
ax.add_patch(Rectangle((60, 28.2), 2.0, 1.6, facecolor=GREEN, edgecolor="none", alpha=0.85)); ax.text(62.7, 29, "train (past)", fontsize=8.3, va="center")
ax.add_patch(Rectangle((60, 25.6), 2.0, 1.6, facecolor="white", edgecolor=GREY, hatch="////", lw=0.6)); ax.text(62.7, 26.4, "embargo (7 d)", fontsize=8.3, va="center")
ax.add_patch(Rectangle((60, 23.0), 2.0, 1.6, facecolor=VERM, edgecolor="none", alpha=0.9)); ax.text(62.7, 23.8, "test (future), leads L = 1 / 3 / 7 d", fontsize=8.3, va="center")
ax.text(80, 20.2, "pool out-of-fold predictions", ha="center", fontsize=8.3, color=GREY, style="italic")

# 4 evaluation
ax.text(24, 14.2, "4. Evaluation", ha="center", fontsize=10.5, weight="bold", color=PURPLE)
box(ax, 2, 5.5, 44, 6.6,
    "AUPRC  ·  calibration (sigmoid, ECE)\ndecision-curve net benefit vs temperature-only alert\nSHAP attribution  ·  bootstrap 95% CIs",
    PURPLE, fs=8.8)
# 5 external validation
ax.text(75, 13.5, "5. External concordance", ha="center", fontsize=10.5, weight="bold", color=SKY)
box(ax, 54, 5.5, 44, 6.6,
    "Spain, 2015–2026 (weekly, ~11 summers)\nEurostat mortality · REE demand · ERA5 heat\nconcordance of tail, coupling, independence, parsimony",
    SKY, tc="black", fs=8.8)
arrow(ax, (11, 18.5), (11, 12.1), color=PURPLE, lw=1.8)
arrow(ax, (46, 8.8), (54, 8.8), color=GREY, lw=1.8)

fig.tight_layout()
p2 = os.path.join(OUT, "fig_study_design.png")
fig.savefig(p2, dpi=300, bbox_inches="tight"); plt.close(fig)

# ============ FIGURE 9 — JOINT HEALTH vs GRID DISTRIBUTION (visualises independence) ============
import pandas as pd
from scipy.stats import kendalltau
panel = pd.read_csv(os.path.join(OUT, "f4_daily_panel.csv"), parse_dates=["date"])
panel["health_excess"] = panel["ed_heat_count"] - panel["ed_heat_baseline"]
panel["grid_stress"] = -panel["grid_surplus"]     # higher = tighter margin = more stress
sub = panel[panel["date"].dt.month.isin([6,7,8,9])].dropna(subset=["health_excess","grid_stress"])
tau = kendalltau(sub["health_excess"], sub["grid_stress"])[0]
hi_h = sub["health_excess"].quantile(0.90); hi_g = sub["grid_stress"].quantile(0.90)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.scatter(sub["health_excess"], sub["grid_stress"], s=16, alpha=0.5, color=BLUE, edgecolor="none")
ax.axvline(hi_h, color=VERM, ls="--", lw=1.1); ax.axhline(hi_g, color=GREEN, ls="--", lw=1.1)
ax.text(hi_h, ax.get_ylim()[1], "  health P90", color=VERM, fontsize=8, va="top")
ax.text(ax.get_xlim()[1], hi_g, "grid P90  ", color=GREEN, fontsize=8, ha="right", va="bottom")
ax.set_xlabel("daily heat-illness ED excess (health)")
ax.set_ylabel("grid stress (negative operating margin)")
ax.set_title(f"Health vs grid stress, warm season (Kendall τ = {tau:+.3f}, near-independent; n = {len(sub)})")
plt.tight_layout()
p3 = os.path.join(OUT, "fig_joint_health_grid.png")
fig.savefig(p3, dpi=300, bbox_inches="tight"); plt.close(fig)

for p in (p1, p2, p3):
    print("wrote", p, "|", round(os.path.getsize(p)/1024,1), "KB")
