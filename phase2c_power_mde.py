"""
F4 — Phase 2c: statistical power / minimum-detectable-effect (MDE) analysis
Applies the statistical-power skill: state honestly what our ~2-year GB window CAN
detect, avoid post-hoc "observed power", report MDE-at-achieved-n + sensitivity, and
bootstrap CIs on the ACTUAL baseline metrics.

Three questions:
  1. correlation MDE — what heat->outcome coupling r is detectable at 80% power for a
     given n? (Fisher-z closed form)                          -> the coupling claims
  2. rare-event rate CIs — how uncertain are the red-day rates with so few positives?
     (Clopper-Pearson exact)                                  -> why binary alerts are shaky
  3. AUPRC uncertainty — bootstrap 95% CI on the real Phase-2 health baseline
                                                              -> why single-fold metrics mislead

Output: data/phase2c_power_report.txt
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, beta
from sklearn.metrics import average_precision_score
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from phase0_data_audit import DATA_DIR

def corr_mde(n, power=0.80, alpha=0.05):
    """Smallest Pearson r detectable at given n (two-sided), via Fisher z."""
    if n <= 4:
        return np.nan
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))

def n_for_r(r, power=0.80, alpha=0.05):
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil((z / np.arctanh(r)) ** 2 + 3))

def cp_ci(k, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return lo, hi

def bootstrap_auprc(y, p, B=3000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(average_precision_score(y[idx], p[idx]))
    return (np.percentile(stats, 2.5), np.percentile(stats, 97.5)) if stats else (np.nan, np.nan)

def main():
    L = []
    def log(s=""):
        print(s); L.append(s)

    log("================ PHASE 2c — POWER / MDE ANALYSIS ================")
    log("(a priori style: MDE at achieved n + sensitivity; no post-hoc observed power)\n")

    log("1) Correlation MDE — smallest heat->outcome r detectable at 80% power, α=.05:")
    for n in (68, 137, 233, 500, 1000):
        log(f"     n={n:5d}   MDE |r| = {corr_mde(n):.3f}")
    r_obs = 0.208
    log(f"   observed within-summer coupling r = {r_obs:+.3f}  (Phase 2b, n=137)")
    log(f"   -> at n=137 MDE={corr_mde(137):.3f}: r={r_obs} is just BELOW the 80%-power")
    log(f"      threshold — detected here (p=.015) but not robustly powered.")
    log(f"   -> to power r={r_obs} at 80%% needs n≈{n_for_r(r_obs)} days "
        f"(~{n_for_r(r_obs)/120:.1f} summers) -> motivates multi-year / multi-region.\n")

    log("2) Rare-event red-day rate — exact 95% CIs (why single-fold binary alerts are shaky):")
    for name, k, n in [("health_red test", 9, 70), ("grid_red test", 3, 70)]:
        lo, hi = cp_ci(k, n)
        log(f"     {name}: {k}/{n} = {k/n:.3f}   95% CI [{lo:.3f}, {hi:.3f}]  (width {hi-lo:.3f})")
    log("   -> grid_red CI spans ~1%–12%: cannot distinguish a good model from luck.\n")

    log("3) Bootstrap 95% CI on the REAL Phase-2 health baseline AUPRC:")
    mp = os.path.join(DATA_DIR, "phase2_marginals.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp)
        for lead in (1, 3, 7):
            sub = m[(m.target == "health_red") & (m.lead == lead)]
            if len(sub) and sub["y"].sum() >= 2:
                ap = average_precision_score(sub["y"], sub["pi"])
                lo, hi = bootstrap_auprc(sub["y"].values, sub["pi"].values)
                log(f"     health_red L={lead}d  AUPRC={ap:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        log("   -> wide CIs confirm: rank models by POOLED rolling-origin CV, not one fold.")
    else:
        log("   (run phase2_baselines.py first to produce phase2_marginals.csv)")

    log("\nCONCLUSIONS (for the paper's limitations + design):")
    log("  • Primary evidence should be the CONTINUOUS targets (better powered) + the")
    log("    coupling correlations, not rare-binary AUPRC on a single fold.")
    log("  • Use rolling-origin / blocked CV to pool test events; always report CIs.")
    log("  • Single-region single-window is underpowered for extremes/compound -> the")
    log("    long-history backbone (2009+) and Paper-2 multi-region are power necessities,")
    log("    not just generalization nice-to-haves.")

    with open(os.path.join(DATA_DIR, "phase2c_power_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log(f"\nSaved: {os.path.join(DATA_DIR,'phase2c_power_report.txt')}")

if __name__ == "__main__":
    main()
