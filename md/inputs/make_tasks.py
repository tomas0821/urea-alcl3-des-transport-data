#!/usr/bin/env python3
"""Write tasks.txt for submit_chain.sh / sbatch_piece.sh: one line per replica "comp T rep snapshot seed".
Replica r of a (comp, T) gets a distinct anneal snapshot (taken >= --min-ps into the anneal, 10 ps apart,
cycling over the three anneals so consecutive replicas come from different anneals). Run on the cluster
inside a job or locally on a copied listing; it only lists files.
Usage: make_tasks.py --root ~/Lammps/production_v3 [--reps 300:12,500:12,600:4,700:4,800:4,900:4] [--min-ps 40]
                     [--exclude 1-1.5/anneal/a3 ...]
--exclude leaves out anneals that are still running (2026-12-13: the gate wave only needs r01, which is the first
snapshot of a1 with or without the excluded anneal). Replicas r02+ then get provisional snapshots: rerun without
--exclude once every anneal has finished, before submitting any r02+ chain."""
import argparse, glob, os, re
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/Lammps/production_v3"))
ap.add_argument("--reps", default="300:12,500:12,600:4,700:4,800:4,900:4")
ap.add_argument("--min-ps", type=float, default=40.0)
ap.add_argument("--out", default="tasks.txt")
ap.add_argument("--exclude", nargs="*", default=[], help="anneal dirs relative to root, e.g. 1-1.5/anneal/a3")
a = ap.parse_args()
reps = [(int(t), int(n)) for t, n in (x.split(":") for x in a.reps.split(","))]
lines, seed = [], 41000
for comp in ("1-1.3", "1-1.5"):
    snaps_by_anneal = []
    for d in sorted(glob.glob(os.path.join(a.root, comp, "anneal", "a*"))):
        if os.path.relpath(d, a.root) in a.exclude:
            print(f"excluded {os.path.relpath(d, a.root)}: r02+ of {comp} are provisional; rerun without --exclude")
            continue
        s = sorted(glob.glob(os.path.join(d, "snap_*.bin")), key=lambda p: int(re.search(r"snap_(\d+)", p).group(1)))
        s = [p for p in s if int(re.search(r"snap_(\d+)", p).group(1)) * 0.025e-3 >= a.min_ps]
        snaps_by_anneal.append(s)
    pool = [x for tup in zip(*snaps_by_anneal) for x in tup] if snaps_by_anneal else []   # interleave anneals
    need = max(n for _, n in reps)
    if len(pool) < need:
        raise SystemExit(f"{comp}: {len(pool)} snapshots after {a.min_ps} ps, need {need}")
    for T, n in reps:
        for r in range(n):
            seed += 1
            lines.append(f"{comp} {T} {r+1:02d} {pool[r]} {seed}")
open(a.out, "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} tasks -> {a.out}; array: --array=0-{len(lines)-1}%7")
