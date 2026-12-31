#!/usr/bin/env python3
"""Per-temperature chain parameters for stage 4b (printed as shell assignments for eval).
300 K and below: 250 ps production in two 125 ps pieces, 62.5 ps SACF window (as in the n = 12 campaign).
Above 300 K: 125 ps in one piece, 25 ps window. Ramp 25 ps, equilibration 50 ps, anneal temperature 900 K.
Each piece must hold whole correlation windows (ave/correlate Nfreq = 10 * Nrepeat steps, 40000 steps per ps)."""
import sys
T = int(sys.argv[1])
p = dict(RAMP_PS=25, EQUIL_PS=50, TANN=900, PIECE_PS=125)
if T <= 300:
    p.update(PROD_PS=250, CORR_NREP=250000)
else:
    p.update(PROD_PS=125, CORR_NREP=100000)
import os
if os.environ.get("PROD_PS_EXT"):    # 2026-12-24: extension of finished runs (1:1.3 500 K to 1 ns)
    p["PROD_PS"] = int(os.environ["PROD_PS_EXT"])
p["CORR_NFREQ"] = 10 * p["CORR_NREP"]
assert p["PROD_PS"] % p["PIECE_PS"] == 0, "production must be a whole number of pieces"
p["NPIECES"] = p["PROD_PS"] // p["PIECE_PS"]
assert (p["PIECE_PS"] * 40000) % p["CORR_NFREQ"] == 0, "piece must hold whole correlation windows"
print(" ".join(f"{k}={v}" for k, v in p.items()))
