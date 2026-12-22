#!/usr/bin/env python3
"""Equilibration and stationarity check for production_v3 runs (cold3 major 1).
Per run: (1) PE drift over the equilibration: mean PE of the last two 12.5-ps windows (meV/atom);
(2) production PE, first quarter vs last quarter (meV/atom), the cold3 metric;
(3) urea O bound to Al (Al-O < 2.5 A) per Al, first vs last production frame.
Flags a run when |drift| > --pe-tol meV/atom or the n_O/Al change exceeds --coord-tol.
Usage: stationarity_check.py ROOT [--pe-tol 2] [--coord-tol 0.03] [--out stationarity_report.md]"""
import argparse, glob, json, os
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--pe-tol", type=float, default=2.0)
ap.add_argument("--coord-tol", type=float, default=0.03); ap.add_argument("--out", default="stationarity_report.md")
a = ap.parse_args()
AL, O, RC = 1, 6, 2.5   # type ids in the production restarts (Al Cl C H N O)

def thermo(log):
    rows, on = [], False
    for line in open(log, errors="replace"):
        t = line.split()
        if t[:2] == ["Step", "c_T"]:
            on = True; continue
        if on and t and t[0] == "Loop":
            on = False; continue
        if on and len(t) == 6:
            try: rows.append([float(x) for x in t])
            except ValueError: pass
    return np.array(rows)

def frames(dump):
    with open(dump) as f:
        while True:
            line = f.readline()
            if not line: return
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n = int(f.readline())
            elif line.startswith("ITEM: BOX BOUNDS"):
                L = np.array([np.diff([float(x) for x in f.readline().split()[:2]])[0] for _ in range(3)])
            elif line.startswith("ITEM: ATOMS"):
                d = np.array([f.readline().split() for _ in range(n)], float)
                yield d[:, 1].astype(int), d[:, 2:5], L

def n_o_per_al(typ, x, L):
    al, o = x[typ == AL], x[typ == O]
    d = al[:, None, :] - o[None, :, :]; d -= L * np.round(d / L)
    bound = (np.linalg.norm(d, axis=2) < RC).any(axis=0)
    return bound.sum() / len(al)

res, lines = {}, ["| run | equil drift (meV/atom) | prod PE last-first quarter (meV/atom) | n_O/Al first → last | flag |", "|---|---|---|---|---|"]
for rj in sorted(glob.glob(os.path.join(a.root, "*", "T*", "r*", "run.json"))):
    d = os.path.dirname(rj); meta = json.load(open(rj)); n = meta.get("natoms") or 1
    r = {"status": meta.get("status")}
    eq = thermo(os.path.join(d, "equil", "equil.log")) if os.path.exists(os.path.join(d, "equil", "equil.log")) else np.empty((0, 6))
    if len(eq):
        ramp_end = meta["ramp_ps"] * 40000
        e = eq[eq[:, 0] > ramp_end]
        w = 25                                   # 12.5 ps at thermo every 0.5 ps
        if len(e) >= 2 * w:
            r["equil_drift_meV_atom"] = 1000 * (e[-w:, 3].mean() - e[-2 * w:-w, 3].mean()) / n
    pr = thermo(os.path.join(d, "log.lammps")) if os.path.exists(os.path.join(d, "log.lammps")) else np.empty((0, 6))
    if len(pr) >= 8:
        q = len(pr) // 4
        r["prod_pe_q4_minus_q1_meV_atom"] = 1000 * (pr[-q:, 3].mean() - pr[:q, 3].mean()) / n
    dump = os.path.join(d, "dump.lammpstrj")
    if os.path.exists(dump):
        fr = list(frames(dump))
        if len(fr) >= 2:
            r["nO_per_Al_first"], r["nO_per_Al_last"] = n_o_per_al(*fr[0]), n_o_per_al(*fr[-1])
    flag = []
    if abs(r.get("equil_drift_meV_atom", 0)) > a.pe_tol: flag.append("equil PE drift")
    if abs(r.get("prod_pe_q4_minus_q1_meV_atom", 0)) > a.pe_tol: flag.append("prod PE drift")
    if "nO_per_Al_first" in r and abs(r["nO_per_Al_last"] - r["nO_per_Al_first"]) > a.coord_tol: flag.append("coordination drift")
    r["flags"] = flag; rel = os.path.relpath(d, a.root); res[rel] = r
    f = lambda k, fmt: (fmt % r[k]) if k in r else "-"
    co = f"{r['nO_per_Al_first']:.2f} → {r['nO_per_Al_last']:.2f}" if "nO_per_Al_first" in r else "-"
    lines.append(f"| {rel} | {f('equil_drift_meV_atom', '%+.2f')} | {f('prod_pe_q4_minus_q1_meV_atom', '%+.2f')} | {co} | {', '.join(flag) or 'ok'} |")
open(a.out, "w").write("\n".join(lines) + "\n"); json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
print("\n".join(lines))
