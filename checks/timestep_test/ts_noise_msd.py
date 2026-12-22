#!/usr/bin/env python3
"""Companion to ts_analyze.py (2026-12-21). (1) Window-to-window spread of the 20 ps means in production r01 at
0.025 fs (PE, P, shear SD), to judge the differences in ts_test.md. (2) Multi-origin all-atom MSD (COM drift
removed, minimum-image unwrapping of frames every 2.5 ps) of the timestep runs (NVT + NVE legs, 40 ps) against
production r01 at the same lags, and of each 40 ps production window, for the spread."""
import glob, os, re, json
import numpy as np
from ts_analyze import thermo_blocks, shear, NAT, PROD, HERE
MASS = np.array([0, 26.982, 35.453, 12.011, 1.008, 14.007, 15.999])


def read_dump(p):
    fr, steps = [], []
    with open(p) as f:
        while True:
            l = f.readline()
            if not l: break
            if l.startswith("ITEM: TIMESTEP"):
                st = int(f.readline()); f.readline(); n = int(f.readline()); f.readline()
                L = np.array([list(map(float, f.readline().split()[:2])) for _ in range(3)]); f.readline()
                a = np.loadtxt([f.readline() for _ in range(n)])
                if steps and st == steps[-1]: continue
                steps.append(st); fr.append((L, a[np.argsort(a[:, 0])]))
    return np.array(steps), fr


def unwrap(fr):
    L = fr[0][0][:, 1] - fr[0][0][:, 0]; ty = fr[0][1][:, 1].astype(int); m = MASS[ty]
    X = [fr[0][1][:, 2:5]]
    for _, a in fr[1:]:
        d = a[:, 2:5] - (X[-1] - 0)  # placeholder, replaced below
        prev = X[-1]; cur = a[:, 2:5]
        d = cur - prev; d -= L * np.round(d / L)
        assert np.abs(d).max() < 0.45 * L.min()
        X.append(prev + d)
    X = np.array(X); com = (X * m[None, :, None]).sum(1) / m.sum()
    return X - com[:, None, :]


def msd(X, lags):
    return np.array([np.mean(np.sum((X[k:] - X[:-k]) ** 2, axis=2)) for k in lags])


out = {}
for d in sorted(glob.glob(os.path.join(HERE, "runs", "*", "T*_dt*"))):
    comp = os.path.basename(os.path.dirname(d)); T, dt = re.match(r"T(\d+)_dt([\d.]+)", os.path.basename(d)).groups()
    key = f"{comp}_T{T}"
    if key not in out:
        P = os.path.join(PROD, comp, f"T{T}", "r01"); n = NAT[comp]
        pr = np.vstack([b for b in thermo_blocks(os.path.join(P, "log.lammps")) if len(b) > 50]); tp = (pr[:, 0] - pr[0, 0]) * 0.025e-3
        pst, PS = shear(os.path.join(P, "shear_pressures.dat")); ts = (pst - pst[0]) * 0.025e-3
        W = [(a, a + 20) for a in np.arange(0, tp[-1] - 19.9, 20)]
        pe = [1e3 * pr[(tp >= a) & (tp < b), 3].mean() / n for a, b in W]
        pp = [pr[(tp >= a) & (tp < b), 2].mean() / 1e3 for a, b in W]
        sd = [PS[(ts >= a) & (ts < b)].std() for a, b in W]
        _, fr = read_dump(os.path.join(P, "dump.lammpstrj")); X = unwrap(fr)
        lags = [1, 2, 4, 8]                                    # 2.5, 5, 10, 20 ps
        full = msd(X, lags)
        win = [msd(X[i:i + 17], lags) for i in range(0, len(X) - 16, 16)]      # 40 ps windows
        out[key] = dict(windows_ps=[list(w) for w in W], pe_window_meV=pe, P_window_kbar=pp, shear_sd_window_bar=sd,
                        pe_window_sd=float(np.std(pe, ddof=1)), P_window_sd=float(np.std(pp, ddof=1)),
                        shear_sd_window_relsd=float(np.std(sd, ddof=1) / np.mean(sd)),
                        msd_prod_full=full.tolist(), msd_prod_40ps_windows=[w.tolist() for w in win],
                        msd10_window_relsd=float(np.std([w[2] for w in win], ddof=1) / full[2]) if len(win) > 1 else None, runs={})
    _, fr = read_dump(os.path.join(d, "dump.lammpstrj")); X = unwrap(fr)
    m = msd(X, [1, 2, 4, 8])
    out[key]["runs"][dt] = dict(n_frames=len(X), msd=m.tolist(), ratio_to_prod=(m / np.array(out[key]["msd_prod_full"])).tolist())
json.dump(out, open(os.path.join(HERE, "ts_noise_msd.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k}: production 20 ps windows: PE SD {v['pe_window_sd']:.2f} meV/atom, P SD {v['P_window_sd']:.2f} kbar, "
          f"shear SD rel. spread {100*v['shear_sd_window_relsd']:.1f}%  (n={len(v['windows_ps'])})")
    print(f"   MSD prod full (2.5/5/10/20 ps): {np.round(v['msd_prod_full'],3).tolist()}; 40 ps windows rel SD at 10 ps: "
          f"{100*v['msd10_window_relsd']:.0f}%" if v['msd10_window_relsd'] else "")
    for dt, r in v["runs"].items():
        print(f"   dt {dt}: frames {r['n_frames']}, MSD {np.round(r['msd'],3).tolist()}, ratio {np.round(r['ratio_to_prod'],2).tolist()}")
