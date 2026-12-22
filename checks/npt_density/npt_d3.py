#!/usr/bin/env python3
"""F018 follow-up (2026-12-21): pairwise D3(BJ, PBE) energy and pressure on the 300 K expansion frames of npt.in, added
to the potential's own pressure and energy (averaged over +-0.5 ps around the frame). Post-hoc: the configurations were
sampled without D3. No three-body term (it adds about +0.6 kbar at the fixed density, d3_check). Usage: npt_d3.py COMP"""
import os, sys, json
import numpy as np
from dftd3.interface import DispersionModel, RationalDampingParam
B, HA, K = 0.529177210903, 27.211386245988, 1602.1766
Z = np.array([0, 13, 17, 6, 1, 7, 8]); comp = sys.argv[1]; d = f"runs/{comp}/T300"
rows = {}
for l in open(d + "/log.lammps"):
    s = l.split()
    if len(s) == 7:
        try: rows[int(s[0])] = [float(x) for x in s[1:]]
        except ValueError: pass
t = np.array([[k] + rows[k] for k in sorted(rows)]); out = []
for fr in open(d + "/dump.lammpstrj").read().split("ITEM: TIMESTEP\n")[1:]:
    q = fr.split("\n"); st, n = int(q[0]), int(q[2]); b = np.array([[float(x) for x in l.split()[:2]] for l in q[4:7]]); L = b[:, 1] - b[:, 0]
    a = np.array([l.split()[:5] for l in q[8:8 + n]], float)
    r = DispersionModel(Z[a[:, 1].astype(int)], (a[:, 2:5] - b[:, 0]) / B, np.diag(L) / B, periodic=np.array([True] * 3)).get_dispersion(RationalDampingParam(method="pbe", atm=False), grad=True)
    V = L.prod(); k = abs(t[:, 0] - st) <= 1000
    out.append(dict(ps=st * 5e-4, rho=float(t[k, 6].mean()), P_model=float(t[k, 2].mean() / 1e3), P_d3=float(-np.trace(np.asarray(r["virial"])) * HA / (3 * V) * K),
                    PE=float(1e3 * t[k, 3].mean() / n), E_d3=float(1e3 * r["energy"] * HA / n)))
for o in out:
    print(f"{comp} {o['ps']:5.1f} ps rho {o['rho']:.3f}  P model {o['P_model']:+6.2f}  D3 {o['P_d3']:+6.2f}  sum {o['P_model']+o['P_d3']:+6.2f} kbar | dE model {o['PE']-out[0]['PE']:+6.1f}  D3 {o['E_d3']-out[0]['E_d3']:+6.1f}  sum {o['PE']-out[0]['PE']+o['E_d3']-out[0]['E_d3']:+6.1f} meV/atom", flush=True)
json.dump(out, open(f"npt_d3_{comp}.json", "w"), indent=1)
