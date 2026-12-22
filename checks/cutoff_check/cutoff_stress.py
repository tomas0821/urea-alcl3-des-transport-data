#!/usr/bin/env python3
"""F017, second part (2026-12-21): DFT stress and forces of two held-out frames against the plane-wave cutoffs.
Reads qe/<frame>/<case>/output (baseline e47_r330 = the stress_check output) and compares with the largest cutoff
(100/800 Ry). Writes cutoff_stress.{md,json}."""
import glob, json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REF = "e100_r800"
ORDER = ["e47_r330", "e47_r330_tight", "e47_r564", "e60_r480", "e80_r640", REF]
RY_BOHR = 25.711043                 # Ry/bohr -> eV/A


def read(p):
    s = open(p).read()
    if "JOB DONE" not in s or "convergence NOT achieved" in s: return None
    i = s.index("total   stress"); rows = s[i:].split("\n")[1:4]
    sig = np.array([[float(x) for x in r.split()[3:6]] for r in rows])          # kbar
    j = s.index("Forces acting on atoms"); k = s.find("The non-local contrib.", j)      # total forces only
    f = np.array([[float(x) for x in m] for m in re.findall(r"atom\s+\d+ type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)", s[j:k if k > 0 else None])])
    n = int(re.search(r"number of atoms/cell\s+=\s+(\d+)", s).group(1)); assert len(f) == n, (p, len(f), n)
    return sig, f * RY_BOHR, float(re.search(r"!\s+total energy\s+=\s+(\S+)", s).group(1)) * 13.605693 / n * 1e3


res = {}; L = ["| Frame | cutoffs (Ry) | P (kbar) | P − P_ref | xy, xz, yz (kbar) | max shear diff. from ref (kbar) | force RMS diff. (eV/Å) |", "|---|---|---|---|---|---|---|"]
for d in sorted(glob.glob(os.path.join(HERE, "qe", "*"))):
    tag = os.path.basename(d); R = {c: read(os.path.join(d, c, "output")) for c in ORDER if os.path.exists(os.path.join(d, c, "output"))}
    ref = R.get(REF); res[tag] = {}
    for c, x in R.items():
        if x is None: L.append(f"| {tag} | {c} | not converged | | | | |"); continue
        sh = x[0][[0, 0, 1], [1, 2, 2]]; P = np.trace(x[0]) / 3
        r = dict(P=float(P), shear=sh.tolist(), E_meV_atom=x[2])
        if ref is not None:
            r.update(dP=float(P - np.trace(ref[0]) / 3), dshear=(sh - ref[0][[0, 0, 1], [1, 2, 2]]).tolist(), dF_rms=float(np.sqrt(np.mean((x[1] - ref[1]) ** 2))))
        res[tag][c] = r
        L.append(f"| {tag} | {c} | {P:.2f} | " + (f"{r['dP']:+.2f}" if ref is not None else "") + " | " + ", ".join(f"{v:+.2f}" for v in sh) + " | "
                 + (f"{max(map(abs, r['dshear'])):.3f} | {r['dF_rms']:.4f} |" if ref is not None else " | |"))
json.dump(res, open(os.path.join(HERE, "cutoff_stress.json"), "w"), indent=1)
open(os.path.join(HERE, "cutoff_stress.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
