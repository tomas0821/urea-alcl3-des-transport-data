"""Side check (2026-12-30): all-atom self-diffusion D, 1:1.3 at 500 K, from the twelve 1 ns trajectories
(md/extension_1ns/1-1.3/T500/rNN/dump.lammpstrj, 401 frames every 2.5 ps, merged by merge_pieces.py).

Same estimator as the paper (reanalysis_eta_v2.replica_D_multi: minimum-image unwrapping, COM removal, multi-origin
MSD, linear fit over lags [1/4, 1/2] of the segment used; alternative window [1/10, 1/2]). Applied to segments of
each run: 0-125 ps (= the paper's data; must reproduce D = 0.0206), the full 0-1000 ps, and later segments, to see
whether D changes with time since the start of production (the anneal at 900 K ends 75 ps before it).
Also the potential energy by 125 ps piece from the joined log. Local, read-only on the data."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)          # ROOT = analysis/
DATA = os.path.normpath(os.path.join(ROOT, "..", "md", "extension_1ns", "1-1.3", "T500"))  # the 1 ns runs
OUTD = os.path.join(HERE, "results_rerun"); os.makedirs(OUTD, exist_ok=True)
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
os.environ["REANALYSIS_OUT"] = os.path.join(OUTD, "ra_out")   # bootstrap cache: copy results/ra_out/ here to reuse it
os.makedirs(os.environ["REANALYSIS_OUT"], exist_ok=True)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import reanalysis_eta_v2 as R

SEGMENTS = [(0, 125), (0, 1000), (125, 1000), (250, 1000), (500, 1000), (0, 250), (250, 500), (500, 750), (750, 1000)]


def unwrap(path):
    steps, L, types, X = R.read_dump(path)
    L = L[0]
    dX = np.diff(X, axis=0); dX -= L * np.round(dX / L)
    assert np.abs(dX).max() < 0.45 * L.min(), path
    U = np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])
    m = np.array([R.MASS_BY_TYPE[t] for t in types])
    com = (U * m[None, :, None]).sum(1) / m.sum()
    U -= (com - com[0])[:, None, :]
    return (steps - steps[0]) * R.dt, U, types


def d_multi(t, U, a, b, frac):
    sel = (t >= a - 1e-9) & (t <= b + 1e-9)
    tt, UU = t[sel] - t[sel][0], U[sel]
    T_run = tt[-1]; nlag = (len(tt) - 1) // 2
    lag = tt[:nlag + 1]; mo = np.zeros(nlag + 1)
    for k in range(1, nlag + 1):
        mo[k] = ((UU[k:] - UU[:-k]) ** 2).sum(-1).mean()
    w = (lag >= frac[0] * T_run - 1e-9) & (lag <= frac[1] * T_run + 1e-9)
    return np.polyfit(lag[w], mo[w], 1)[0] / 6.0


s = R.SYSTEMS["1:1.3"]
res = {f"{a}-{b}": [] for a, b in SEGMENTS}; res_alt = {f"{a}-{b}": [] for a, b in SEGMENTS}
for lab in s["replica_groups"][500]:
    r = lab.split("/")[1]
    t, U, types = unwrap(os.path.join(DATA, r, "dump.lammpstrj"))
    assert len(t) == 401 and abs(t[-1] - 1000) < 1e-6, r
    # frames vs LAMMPS's single-origin msd.dat at the last frame, as the paper checks
    st, ms = R.read_msd(os.path.join(DATA, r, "msd.dat"))
    ratio = ((U[-1] - U[0]) ** 2).sum(-1).mean() / np.interp(40_000_000, st, ms)
    assert abs(ratio - 1) < 0.02, (r, ratio)
    for a, b in SEGMENTS:
        res[f"{a}-{b}"].append(d_multi(t, U, a, b, R.D_WIN)); res_alt[f"{a}-{b}"].append(d_multi(t, U, a, b, R.D_WIN_ALT))
paper = [g for g in json.load(open(os.path.join(ROOT, "results", "reanalysis_v2.json")))["groups"]
         if g["comp"] == "1:1.3" and g["T_nom"] == 500][0]
print(f"paper (125 ps runs, multi-origin, lags 1/4-1/2): D = {paper['D']:.4f} ± {paper['D_se']:.4f} A^2/ps")
print(f"{'segment (ps)':>13} {'D (1/4-1/2)':>18} {'D_alt (1/10-1/2)':>18}")
out = {}
for k in res:
    v, va = np.array(res[k]), np.array(res_alt[k])
    out[k] = dict(D=float(v.mean()), D_se=float(v.std(ddof=1) / np.sqrt(len(v))), D_alt=float(va.mean()),
                  D_alt_se=float(va.std(ddof=1) / np.sqrt(len(va))), D_rep=[float(x) for x in v])
    print(f"{k:>13} {v.mean():.4f} ± {out[k]['D_se']:.4f}    {va.mean():.4f} ± {out[k]['D_alt_se']:.4f}")
# potential energy by 125 ps piece (joined log; duplicate join rows dropped)
PE = []
for lab in s["replica_groups"][500]:
    rows = []
    for line in open(os.path.join(DATA, lab.split("/")[1], "log.lammps")):
        p = line.split()
        if len(p) == 6:
            try:
                int(p[0]); rows.append([float(x) for x in p])
            except ValueError:
                pass
    A = np.array(rows); A = A[np.unique(A[:, 0], return_index=True)[1]]
    k = np.minimum((A[:, 0] * R.dt // 125).astype(int), 7)
    PE.append([A[k == j, 3].mean() for j in range(8)])
PE = np.array(PE); d = (PE - PE[:, [0]]) / 1056 * 1e3                # meV/atom relative to piece 1
out["PE_meV_per_atom_vs_piece1"] = dict(mean=d.mean(0).tolist(), se=(d.std(0, ddof=1) / np.sqrt(len(d))).tolist())
print("PE vs piece 1 (meV/atom):", " ".join(f"{x:+.2f}" for x in d.mean(0)),
      "\n          SE:", " ".join(f"{x:.2f}" for x in d.std(0, ddof=1) / np.sqrt(len(d))))
json.dump(out, open(os.path.join(OUTD, "final_D.json"), "w"), indent=1)
