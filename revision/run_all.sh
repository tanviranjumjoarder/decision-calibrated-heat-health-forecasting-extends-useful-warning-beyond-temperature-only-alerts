#!/usr/bin/env bash
# Regenerate every revision result (results_revision/) and figure (figures_revision/)
# from the dated data snapshots listed in data/MANIFEST.csv. Run from any directory:
#   bash revision/run_all.sh
# Needs the environment in requirements-revision.txt (Python 3.12, CPU only).
# r4_tsfm.py downloads the pinned Chronos-Bolt weights from Hugging Face on first use
# (revisions in results_revision/R4_model_revisions.csv); it is the slowest step.
# All other steps read only local files.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"

"$PY" revision/verify_manifest.py
for s in r1_main r2_sensitivity r3_mechanism r4_tsfm r5_dependence r6_spain \
         r7_humidity r8_coefficients r9_classical_benchmarks r10_holdout_2026 add_fold_ids r11_robustness make_figures; do
  echo "=== revision/$s.py"
  "$PY" "revision/$s.py"
done
echo "All revision results and figures regenerated."
