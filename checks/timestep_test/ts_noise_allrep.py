#!/usr/bin/env python3
"""Noise yardstick for ts_noise_msd.py (2026-12-21): across all production replicas at 0.025 fs, the spread of
(a) MSD at 10 and 20 ps lags over 40 ps windows and (b) the shear-stress SD over 20 ps windows sampled every
0.1 ps, i.e. measured exactly as in the timestep runs."""
import glob, os, json
import numpy as np
from ts_analyze import shear, PROD, HERE
from ts_noise_msd import read_dump, unwrap, msd
res = {}
for comp in ("1-1.3", "1-1.5"):
    for T in (300, 900):
        m10, m20, sds = [], [], []
        for r in sorted(glob.glob(os.path.join(PROD, comp, f"T{T}", "r*"))):
            if not os.path.exists(os.path.join(r, "dump.lammpstrj")): continue
            _, fr = read_dump(os.path.join(r, "dump.lammpstrj")); X = unwrap(fr); full = msd(X, [4, 8])
            for i in range(0, len(X) - 16, 16):
                w = msd(X[i:i + 17], [4, 8]); m10.append(w[0] / full[0]); m20.append(w[1] / full[1])
            st, S = shear(os.path.join(r, "shear_pressures.dat")); t = (st - st[0]) * 0.025e-3
            S = S[::40]; t = t[::40]; full_sd = S.std()
            for a in np.arange(0, t[-1] - 19.9, 20):
                sds.append(S[(t >= a) & (t < a + 20)].std() / full_sd)
        res[f"{comp}_T{T}"] = dict(n_msd_windows=len(m10), msd10_ratio_sd=float(np.std(m10, ddof=1)), msd20_ratio_sd=float(np.std(m20, ddof=1)),
                                   msd10_ratio_range=[float(min(m10)), float(max(m10))], n_shear_windows=len(sds),
                                   shear_sd_ratio_sd=float(np.std(sds, ddof=1)), shear_sd_ratio_range=[float(min(sds)), float(max(sds))])
        v = res[f"{comp}_T{T}"]
        print(f"{comp} T{T}: MSD(10 ps) 40-ps-window/run ratio SD {100*v['msd10_ratio_sd']:.0f}% (range {v['msd10_ratio_range'][0]:.2f}-{v['msd10_ratio_range'][1]:.2f}, n={v['n_msd_windows']}), "
              f"MSD(20 ps) {100*v['msd20_ratio_sd']:.0f}%; shear SD 20-ps-window/run SD {100*v['shear_sd_ratio_sd']:.1f}% "
              f"(range {v['shear_sd_ratio_range'][0]:.2f}-{v['shear_sd_ratio_range'][1]:.2f}, n={v['n_shear_windows']})")
json.dump(res, open(os.path.join(HERE, "ts_noise_allrep.json"), "w"), indent=1)
