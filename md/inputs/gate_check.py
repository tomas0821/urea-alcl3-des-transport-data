#!/usr/bin/env python3
"""Stage-3 gate: per-atom committee force deviation (models 0-3) over the last --window-ps of each run.
Gate: fraction of atoms with deviation > 0.25 eV/A below 1% for every (composition, T); also reports > 1.0.
Reads devi files written by pair_style deepmd ... atomic (cols: step, 3 virial devi, 3 force devi, per-atom f devi),
out_freq 4000 steps = 0.1 ps. Files: <comp>/anneal/a*/devi_anneal.out, <comp>/T*/r*/equil/devi_equil.out,
<comp>/T*/r*/devi.out. Per-element medians use the atom types of the run's first dump frame (Al Cl C H N O).
Usage: gate_check.py ROOT [--window-ps 25] [--which equil|prod|anneal|all] [--out gate_report.md]"""
import argparse, collections, glob, json, os, sys
import numpy as np
EL = {1: "Al", 2: "Cl", 3: "C", 4: "H", 5: "N", 6: "O"}
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--window-ps", type=float, default=25.0)
ap.add_argument("--which", default="all"); ap.add_argument("--out", default="gate_report.md")
ap.add_argument("--lo", type=float, default=0.25); ap.add_argument("--hi", type=float, default=1.0)
ap.add_argument("--limit", type=float, default=0.01)
a = ap.parse_args()
nlast = int(round(a.window_ps / 0.1))

def tail(path, n):
    dq = collections.deque(maxlen=n)
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        dq.append(line)
    return np.array([np.array(l.split(), float) for l in dq])

def first_types(dump):
    if not os.path.exists(dump):
        return None
    with open(dump) as f:
        for line in f:
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n = int(next(f))
            if line.startswith("ITEM: ATOMS"):
                rows = [next(f).split() for _ in range(n)]
                return np.array([int(r[1]) for r in sorted(rows, key=lambda r: int(r[0]))])
    return None

pats = {"anneal": ("*/anneal/a*/devi_anneal.out", "anneal.lammpstrj"),
        "equil": ("*/T*/r*/equil/devi_equil.out", "equil.lammpstrj"),
        "prod": ("*/T*/r*/devi.out", "dump.lammpstrj")}
rows, out = [], {}
for kind, (pat, dumpname) in pats.items():
    if a.which not in ("all", kind):
        continue
    for f in sorted(glob.glob(os.path.join(a.root, pat))):
        arr = tail(f, nlast)
        if arr.size == 0:
            continue
        per = arr[:, 7:]
        rel = os.path.relpath(f, a.root); parts = rel.split(os.sep); comp = parts[0]
        T = 900 if kind == "anneal" else int(parts[1][1:])
        typ = first_types(os.path.join(os.path.dirname(f), dumpname))
        el = {}
        if typ is not None and len(typ) == per.shape[1]:
            el = {EL[t]: float(np.median(per[:, typ == t])) for t in EL if (typ == t).any()}
        r = dict(kind=kind, comp=comp, T=T, file=rel, frames=len(arr), frame_max_median=float(np.median(arr[:, 4])),
                 frac_gt_lo=float((per > a.lo).mean()), frac_gt_hi=float((per > a.hi).mean()), element_median=el)
        r["pass"] = r["frac_gt_lo"] < a.limit
        rows.append(r); out[rel] = r
lines = [f"# Stage-3 gate: committee deviation over the last {a.window_ps:g} ps (criterion: < {100*a.limit:g}% of atoms > {a.lo} eV/Å)", "",
         f"| run | kind | comp | T (K) | frames | median frame max (eV/Å) | atoms > {a.lo} | atoms > {a.hi} | worst element (median) | gate |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    w = max(r["element_median"], key=r["element_median"].get) if r["element_median"] else "-"
    wv = f" {r['element_median'][w]:.3f}" if r["element_median"] else ""
    lines.append(f"| {r['file']} | {r['kind']} | {r['comp']} | {r['T']} | {r['frames']} | {r['frame_max_median']:.3f} | "
                 f"{100*r['frac_gt_lo']:.2f}% | {100*r['frac_gt_hi']:.3f}% | {w}{wv} | {'PASS' if r['pass'] else 'FAIL'} |")
verdict = "PASS" if rows and all(r["pass"] for r in rows) else ("NO DATA" if not rows else "FAIL")
lines += ["", f"**Overall: {verdict}** ({sum(r['pass'] for r in rows)}/{len(rows)} runs pass)"]
open(a.out, "w").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
print("\n".join(lines))
sys.exit(0 if verdict == "PASS" else 1)
