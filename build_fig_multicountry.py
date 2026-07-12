"""Figure 18 - multi-country external validation of the heat->mortality coupling.
Reads results/phase11_multicountry.csv (real computed values) and draws a
publication-quality horizontal bar chart, Okabe-Ito palette, 300 DPI.
"""
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ORANGE="#E69F00"; SKY="#56B4E9"; GREEN="#009E73"; BLUE="#0072B2"; VERM="#D55E00"; GREY="#7F7F7F"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

R = pd.read_csv(os.path.join(OUT, "phase11_multicountry.csv")).sort_values("r").reset_index(drop=True)
sig = R["p"] < 0.05
heavy = R["gpd_xi"] > 0

fig, ax = plt.subplots(figsize=(8.2, 6.0))
y = np.arange(len(R))
colors = [GREEN if s else GREY for s in sig]
ax.barh(y, R["r"], color=colors, edgecolor="black", linewidth=0.5, height=0.68)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(y)
labels = [f"{c}" for c in R["country"]]
ax.set_yticklabels(labels)
# annotate GPD tail shape and significance
for i, row in R.iterrows():
    star = "" if row["p"] < 0.05 else "  (ns)"
    xlab = max(row["r"], 0.0) + 0.015     # always to the right of zero, never over country names
    ax.text(xlab, i, f"r={row['r']:+.2f}{star}   ξ={row['gpd_xi']:+.2f}",
            va="center", ha="left", fontsize=8.0, color="black")
ax.set_xlim(-0.15, 0.75)
ax.set_xlabel("Summer heat–mortality correlation (Pearson r, weekly)")
ax.set_title("Multi-country external concordance: heat drives summer mortality in 12 of 14 countries\n"
             "(Eurostat weekly all-cause mortality + Open-Meteo ERA5 heat, 2015–2024, pandemic years excluded)",
             fontsize=10.5, weight="bold")
legend = [Patch(facecolor=GREEN, edgecolor="black", label="significant (p < 0.05)"),
          Patch(facecolor=GREY, edgecolor="black", label="not significant")]
ax.legend(handles=legend, loc="lower right", frameon=True, fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
p = os.path.join(OUT, "fig_multicountry.png")
fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
print("wrote", p, "|", round(os.path.getsize(p)/1024, 1), "KB")
