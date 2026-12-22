#!/usr/bin/env python3
"""F012 timestep test analysis (2026-12-21). For each case <comp>/T<T>_dt<dt> (copied from the cluster's
~/Lammps/timestep_test) compares the 20 ps NVT leg at dt = 0.25 / 0.5 fs with production replica r01 at 0.025 fs
(production_v3/<comp>/T<T>/r01, same potential, same thermostat), and measures energy conservation in the 20 ps
NVE leg. Metrics: mean T, potential energy and pressure (NVT, first 2 ps dropped); shear-stress SD (pxy, pxz, pyz
pooled, the quantity whose autocorrelation gives eta); committee force deviation; NVE total-energy drift
(linear fit, meV/atom/ps) and RMS fluctuation. Production reference: last 20 ps and the whole run.
Usage: ts_analyze.py [--out ts_test]"""
import glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PROD = os.path.join(HERE, "..", "production_v3")
NAT = {"1-1.3": 1056, "1-1.5": 1120}


def thermo_blocks(log):
    """List of arrays (step, T, press, pe, ke, etot) per run command."""
    blocks, cur, on = [], [], False
    for line in open(log):
        s = line.split()
        if s[:2] == ["Step", "c_T"]:
            on, cur = True, []; continue
        if on and (line.startswith("Loop time") or not s):
            if cur: blocks.append(np.array(cur))
            on = False; continue
        if on:
            try: cur.append([float(x) for x in s[:6]])
            except ValueError: pass
    if on and cur: blocks.append(np.array(cur))
    return blocks


def shear(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 0], a[:, 1:4]


def devi(path, max_rows=None):
    a = np.loadtxt(path, usecols=(0, 4, 6), max_rows=max_rows)
    return a


def block_se(x, nb=5):
    b = np.array_split(np.asarray(x), nb)
    m = np.array([y.mean() for y in b])
    return float(m.std(ddof=1) / np.sqrt(nb))


rows = []
for d in sorted(glob.glob(os.path.join(HERE, "runs", "*", "T*_dt*"))):
    comp = os.path.basename(os.path.dirname(d)); m = re.match(r"T(\d+)_dt([\d.]+)", os.path.basename(d))
    T, dt = int(m.group(1)), float(m.group(2)); n = NAT[comp]
    if not os.path.exists(os.path.join(d, "log.lammps")): continue
    B = thermo_blocks(os.path.join(d, "log.lammps"))
    r = dict(comp=comp, T=T, dt_fs=dt, complete=len(B) == 2 and len(B[1]) > 10)
    nvt = B[0]; tps = nvt[:, 0] * dt * 1e-3
    k = tps >= 2.0
    r.update(T_nvt=float(nvt[k, 1].mean()), T_nvt_se=block_se(nvt[k, 1]), pe_nvt_meV=float(1e3 * nvt[k, 3].mean() / n),
             pe_nvt_se=1e3 * block_se(nvt[k, 3]) / n, P_nvt_bar=float(nvt[k, 2].mean()), P_nvt_se=block_se(nvt[k, 2]))
    if r["complete"]:
        nve = B[1]; t = (nve[:, 0] - nve[0, 0]) * dt * 1e-3; e = 1e3 * nve[:, 5] / n
        c = np.polyfit(t, e, 1)
        r.update(nve_drift_meV_atom_ps=float(c[0]), nve_drift_total_meV_atom=float(c[0] * (t[-1] - t[0])),
                 nve_rms_meV_atom=float(np.std(e - np.polyval(c, t))), T_nve=float(nve[:, 1].mean()),
                 nve_ps=float(t[-1]))
    st, S = shear(os.path.join(d, "shear_pressures.dat")); tS = st * dt * 1e-3
    nvt_end = nvt[-1, 0]
    kS = (tS >= 2.0) & (st <= nvt_end)
    r["shear_sd_nvt_bar"] = float(S[kS].std())
    r["shear_sd_nve_bar"] = float(S[st > nvt_end].std()) if (st > nvt_end).any() else None
    dv = devi(os.path.join(d, "devi.out"))
    r.update(devi_f_max_mean=float(dv[:, 1].mean()), devi_f_max_max=float(dv[:, 1].max()), devi_f_avg_mean=float(dv[:, 2].mean()))
    # production reference (0.025 fs)
    P = os.path.join(PROD, comp, f"T{T}", "r01")
    pb = thermo_blocks(os.path.join(P, "log.lammps"))
    pr = np.vstack([b for b in pb if len(b) > 50])        # production thermo (every 0.5 ps); equil logs are separate
    tp = (pr[:, 0] - pr[0, 0]) * 0.025e-3; last = tp >= tp[-1] - 20
    pst, PS = shear(os.path.join(P, "shear_pressures.dat")); tps_ = (pst - pst[0]) * 0.025e-3
    pdv = devi(os.path.join(P, "devi.out"))
    r["ref"] = dict(T_all=float(pr[:, 1].mean()), T_last20=float(pr[last, 1].mean()),
                    pe_all_meV=float(1e3 * pr[:, 3].mean() / n), pe_last20_meV=float(1e3 * pr[last, 3].mean() / n),
                    pe_last20_se=1e3 * block_se(pr[last, 3]) / n,
                    P_all_bar=float(pr[:, 2].mean()), P_last20_bar=float(pr[last, 2].mean()), P_last20_se=block_se(pr[last, 2]),
                    shear_sd_all_bar=float(PS.std()), shear_sd_last20_bar=float(PS[tps_ >= tps_[-1] - 20].std()),
                    devi_f_max_mean=float(pdv[:, 1].mean()), devi_f_max_max=float(pdv[:, 1].max()),
                    prod_ps=float(tp[-1]))
    rows.append(r)

out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "ts_test")
json.dump(rows, open(out + ".json", "w"), indent=1)
L = ["| Run | dt (fs) | T NVT (K) | PE − PE_ref,last 20 ps (meV/atom) | P − P_ref (kbar) | shear SD / ref | max force dev. mean / max (eV/Å) | NVE drift (meV/atom/ps) | NVE drift over 20 ps (meV/atom) |",
     "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    f = r["ref"]
    L.append(f"| {r['comp']} {r['T']} K | 0.025 (ref) | {f['T_last20']:.0f} | 0 ± {f['pe_last20_se']:.2f} | 0 ± {f['P_last20_se']/1e3:.2f} | 1 | "
             f"{f['devi_f_max_mean']:.3f} / {f['devi_f_max_max']:.3f} | n/a | n/a |") if r["dt_fs"] == min(x["dt_fs"] for x in rows if x["comp"] == r["comp"] and x["T"] == r["T"]) else None
    dpe = r["pe_nvt_meV"] - f["pe_last20_meV"]; se = np.hypot(r["pe_nvt_se"], f["pe_last20_se"])
    dP = (r["P_nvt_bar"] - f["P_last20_bar"]) / 1e3; seP = np.hypot(r["P_nvt_se"], f["P_last20_se"]) / 1e3
    L.append(f"| {r['comp']} {r['T']} K | {r['dt_fs']} | {r['T_nvt']:.0f} | {dpe:+.2f} ± {se:.2f} | {dP:+.2f} ± {seP:.2f} | "
             f"{r['shear_sd_nvt_bar']/f['shear_sd_last20_bar']:.3f} | {r['devi_f_max_mean']:.3f} / {r['devi_f_max_max']:.3f} | "
             + (f"{r['nve_drift_meV_atom_ps']:+.4f} | {r['nve_drift_total_meV_atom']:+.3f} |" if r["complete"] else "incomplete | |"))
open(out + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
