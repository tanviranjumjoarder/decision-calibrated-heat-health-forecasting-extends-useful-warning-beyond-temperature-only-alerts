"""
F4 — Phase 1b: joint-probability target refactor (fixes N5; enables N3)

The compound (health-red AND grid-red) day is ultra-rare (n=1 in 2024-26), so it
cannot be a supervised binary target. Instead we build a JOINT-PROBABILITY framework:

  1. continuous severities for each domain (never degenerate)
  2. peaks-over-threshold (POT) + Generalized-Pareto tail marginals, so a red-day
     probability can be EXTRAPOLATED into the tail rather than capped at empirical freq
  3. marginal red-day labels + tail exceedance probabilities  (what the two models predict)
  4. an empirical DEPENDENCE estimate (Kendall tau + co-exceedance odds) to parameterise
     the joint combiner and test whether independence is a fair assumption
  5. the joint-alert recipe:  P(health-red ∧ grid-red) = combine(pi_H, pi_G ; theta)
     evaluated later with tail/extreme-conformal calibration (N3), not accuracy on n=1

Outputs:
  data/f4_targets_joint.csv       — severities, tail probs, marginal + compound labels
  data/phase1b_joint_report.txt   — GPD params, dependence, joint-vs-independence lift
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import genpareto, kendalltau
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from phase0_data_audit import DATA_DIR

WARM = [6, 7, 8, 9]

def pot_gpd(x, u_q=0.90):
    """Peaks-over-threshold GPD tail. Returns (u, zeta_u, xi, sigma, tail_prob_fn)."""
    x = pd.Series(x).dropna().values
    u = np.quantile(x, u_q)
    exc = x[x > u] - u
    zeta_u = len(exc) / len(x)                     # P(X > u) empirical
    if len(exc) >= 15:
        xi, loc, sigma = genpareto.fit(exc, floc=0)
    else:                                          # too few exceedances -> exponential-ish
        xi, sigma = 0.0, max(exc.mean(), 1e-6) if len(exc) else 1.0
    def tail_prob(v):                              # P(X > v)
        v = np.asarray(v, float)
        out = np.empty_like(v)
        hi = v > u
        out[~hi] = np.clip(np.mean(x[None, :] > v[~hi, None], axis=1), 1e-6, 1) if (~hi).any() else out[~hi]
        if hi.any():
            out[hi] = zeta_u * genpareto.sf(v[hi] - u, xi, loc=0, scale=sigma)
        return np.clip(out, 1e-9, 1.0)
    return dict(u=u, zeta_u=zeta_u, xi=xi, sigma=sigma, tail_prob=tail_prob)

def main():
    p = pd.read_csv(os.path.join(DATA_DIR, "f4_model_table.csv"), parse_dates=["date"])
    warm = p["date"].dt.month.isin(WARM)

    # ---- continuous severities (higher = worse) ------------------------------
    p["health_sev"] = p.get("ed_excess", np.nan)              # ED over UKHSA baseline
    p["grid_sev"] = -p.get("grid_surplus", np.nan)            # low surplus = high stress
    d = p[warm].dropna(subset=["health_sev", "grid_sev"]).copy()

    # ---- POT / GPD tail marginals -------------------------------------------
    gh = pot_gpd(d["health_sev"]);  gg = pot_gpd(d["grid_sev"])
    d["health_tailp"] = gh["tail_prob"](d["health_sev"].values)   # P(exceed) small=extreme
    d["grid_tailp"]   = gg["tail_prob"](d["grid_sev"].values)
    d["health_redness"] = 1 - d["health_tailp"]                   # large = extreme
    d["grid_redness"]   = 1 - d["grid_tailp"]

    # ---- marginal red-day labels (tail threshold = top decile, warm season) --
    d["health_red"] = (d["health_sev"] >= d["health_sev"].quantile(0.90)).astype(int)
    d["grid_red"]   = (d["grid_sev"]   >= d["grid_sev"].quantile(0.90)).astype(int)
    d["compound_red"] = (d["health_red"] & d["grid_red"]).astype(int)

    # ---- dependence (justifies independence vs copula) ----------------------
    tau, _ = kendalltau(d["health_sev"], d["grid_sev"])
    pH, pG = d["health_red"].mean(), d["grid_red"].mean()
    p_joint_obs = d["compound_red"].mean()
    p_joint_indep = pH * pG
    lift = p_joint_obs / p_joint_indep if p_joint_indep > 0 else np.nan

    # ---- graded joint co-severity (non-degenerate replacement for the binary)-
    d["joint_cosev"] = np.sqrt(d["health_redness"] * d["grid_redness"])  # geo-mean

    d.to_csv(os.path.join(DATA_DIR, "f4_targets_joint.csv"), index=False)

    lines = []
    def log(s=""):
        print(s); lines.append(s)
    log("================ PHASE 1b — JOINT-PROBABILITY TARGETS ================")
    log(f"warm-season modelling days: {len(d)}  "
        f"({d['date'].min().date()} -> {d['date'].max().date()})")
    log("")
    log("Tail marginals (peaks-over-threshold, u = 90th pct):")
    log(f"  HEALTH  u={gh['u']:.2f}  P(X>u)={gh['zeta_u']:.3f}  xi={gh['xi']:+.3f}  sigma={gh['sigma']:.3f}")
    log(f"  GRID    u={gg['u']:.1f}  P(X>u)={gg['zeta_u']:.3f}  xi={gg['xi']:+.3f}  sigma={gg['sigma']:.1f}")
    log("  (xi>0 => heavy tail: rare events heavier than exponential — extrapolatable)")
    log("")
    log("Marginal red-day rates (what the two probability models predict):")
    log(f"  P(health_red)={pH:.3f}   P(grid_red)={pG:.3f}")
    log("")
    log("Dependence between health & grid severity (warm season):")
    log(f"  Kendall tau = {tau:+.3f}")
    log(f"  observed joint rate      P(H&G) = {p_joint_obs:.4f}  (n={int(d['compound_red'].sum())})")
    log(f"  independence product     pH*pG  = {p_joint_indep:.4f}")
    log(f"  dependence lift          obs/indep = {lift:.2f}x" if np.isfinite(lift) else
        "  dependence lift          n/a (no co-exceedance observed)")
    log("")
    log("Joint-alert recipe (Phase 5): predict pi_H(t+L), pi_G(t+L) with calibrated")
    log("marginals, combine as P(H&G)=C(pi_H,pi_G; tau) [independence if tau~0], and")
    log("score with tail/extreme-conformal reliability — NOT accuracy on the single")
    log("observed compound day. Continuous 'joint_cosev' gives a graded training/plot target.")
    log("")
    log(f"Saved: {os.path.join(DATA_DIR,'f4_targets_joint.csv')}  cols: "
        f"health_sev, grid_sev, health_tailp, grid_tailp, health_red, grid_red, "
        f"compound_red, joint_cosev")
    with open(os.path.join(DATA_DIR, "phase1b_joint_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    main()
