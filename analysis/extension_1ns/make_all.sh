#!/usr/bin/env bash
# make_all.sh (2026-12-30): Supplementary Material Section S5 and Fig. S5 from the twelve 1:1.3 runs at 500 K
# extended to 1 ns (md/extension_1ns/). Writes results_rerun/; compare with results/.
#   ./make_all.sh           about 12 h on 12 cores, mostly the replica bootstrap of final_eta.py (five windows, about
#                           5.5 h) and final_eta_250.py (about 6 h)
#   ./make_all.sh --cache   reuse the 250 ps bootstrap shipped in results/ra_out_250/ (keyed by a hash of its input, so
#                           only reused if the data give the same running integrals). final_eta.py always recomputes:
#                           its five windows share one cache entry, which holds the last window only.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results_rerun
if [ "${1:-}" = "--cache" ]; then
  for d in ra_out ra_out_250; do mkdir -p "results_rerun/$d"; cp "results/$d/bootstrap_eta_cache.json" "results_rerun/$d/"; done
fi
for s in final_eta final_eta_250 longer_windows_final final_D msd_slope fig_S5; do
  echo "== $s"
  python3 "$s.py" 2>&1 | grep -v -e findfont -e ' done$' | tee "results_rerun/$s.log"
done
echo "make_all.sh: done"
