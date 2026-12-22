#!/usr/bin/env python3
"""urea_integrity_v3.py (2026-12-20): is every urea molecule intact in every production frame of production_v3?
Intact urea: a C with exactly 2 N (< 1.8 Å) and 1 O (< 1.7 Å), each of those N with exactly 2 H (< 1.4 Å).
Tighter cutoffs (1.6/1.45/1.25 Å) flag single frames in 24 runs, all from transiently stretched bonds (C-O 1.45-1.50,
C-N 1.62-1.65, N-H 1.25-1.29 Å), plus one frame with an H at 1.04 Å from O (1-1.3/T800/r04).
Types (pair_coeff order): 1 Al, 2 Cl, 3 C, 4 H, 5 N, 6 O. Output: speciation_census_v3/urea_integrity_v3.md."""
import glob, json, os
import numpy as np

def frames(path):
    with open(path) as f:
        while True:
            line = f.readline()
            if not line: return
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n = int(f.readline()); f.readline()
                L = np.array([list(map(float, f.readline().split()[:2])) for _ in range(3)])
                f.readline()
                a = np.loadtxt([f.readline() for _ in range(n)])
                yield L[:, 1] - L[:, 0], a

def nb(A, B, box, rc):
    d = A[:, None, :] - B[None, :, :]; d -= box * np.round(d / box)
    return (np.einsum("ijk,ijk->ij", d, d) < rc * rc)

rows, worst = [], {}
for run in sorted(glob.glob("production_v3/1-1.*/T*/r*/run.json")):
    if json.load(open(run)).get("status") != "complete": continue
    d = os.path.dirname(run); key = os.path.relpath(d, "production_v3"); mins = None; nf = 0
    for box, a in frames(os.path.join(d, "dump.lammpstrj")):
        t = a[:, 1].astype(int); x = a[:, 2:5]
        C, H, N, O = (x[t == k] for k in (3, 4, 5, 6))
        CN, CO, NH = nb(C, N, box, 1.8), nb(C, O, box, 1.7), nb(N, H, box, 1.4)
        nH = NH.sum(1)
        ok = (CN.sum(1) == 2) & (CO.sum(1) == 1) & np.array([np.all(nH[CN[i]] == 2) for i in range(len(C))])
        k = int(ok.sum()); mins = k if mins is None else min(mins, k); nf += 1
    rows.append((key, len(C), nf, mins)); worst[key] = mins
bad = [r for r in rows if r[3] != r[1]]
md = [f"Runs checked: {len(rows)}; frames: {sum(r[2] for r in rows)}; runs with a non-intact urea in any frame: {len(bad)}", ""]
md += ["| run | urea | frames | min intact |", "|---|---|---|---|"] + [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in (bad or rows[:3])]
os.makedirs("speciation_census_v3", exist_ok=True)
open("speciation_census_v3/urea_integrity_v3.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
