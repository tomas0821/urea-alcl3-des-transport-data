#!/usr/bin/env bash
# make_all.sh  (2026-12-10): rebuild every transport number, table and figure from the run files in one go.
#   ./make_all.sh        default campaign of runs_config.json (n12: data in urea_AlCl3_*/gpu_corrected_density -> reanalysis_v2/)
#   ./make_all.sh v3     stage-4 production (production_v3/ -> reanalysis_v3/)
# Steps: list the runs found (run_discovery.py), fit eta and D (reanalysis_eta_v2.py), write tables and
# figures (reanalysis_v2_outputs.py). Runs locally; never on the cluster login node. See README_analysis.md.
set -euo pipefail
cd "$(dirname "$0")"
if [ $# -ge 1 ]; then export ANALYSIS_CAMPAIGN="$1"; fi
python3 run_discovery.py
python3 reanalysis_eta_v2.py
python3 reanalysis_v2_outputs.py
echo "make_all.sh: done (campaign ${ANALYSIS_CAMPAIGN:-default})"
