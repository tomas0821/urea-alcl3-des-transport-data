"""
speciation_census_v3.py  (2026-12-20)

Al speciation census of the stage-4 production (campaign v3, tree layout production_v3/<comp>/T<T>/r<NN>/),
from each run's production dump (dump.lammpstrj: id type x y z, one frame every 2.5 ps). Same
classification as speciation_census.py (cold3 major 3), imported from it: Al first shell by Cl and urea-O
neighbours, Al joined through shared Cl form one cluster, species counted per Al atom. Same fixed cutoffs
(Al-Cl 2.8 A, Al-O 2.5 A); the pooled RDFs of these frames are printed so the cutoffs can be checked to
sit in the gap after the first peak.

Per run: first frame (start of production), last frame (end) and the mean over all frames.
Only runs whose run.json has status "complete" are used. Runs locally; writes only to speciation_census_v3/.
"""
import os
import glob
import json
import numpy as np
from collections import Counter
from speciation_census import classify, pair_dist

ROOT = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.join(ROOT, "production_v3")
OUT = os.path.join(ROOT, "speciation_census_v3")
RC_CL, RC_O = 2.8, 2.5


def frames(path):
    """Yield (step, types, xyz, L) for every frame of a LAMMPS dump with id/type/x/y/z columns."""
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline())
            f.readline()
            n = int(f.readline())
            f.readline()
            L = np.array([np.ptp([float(v) for v in f.readline().split()[:2]]) for _ in range(3)])
            cols = f.readline().split()[2:]
            a = np.array([f.readline().split() for _ in range(n)], dtype=float)
            a = a[np.argsort(a[:, cols.index("id")])]
            yield step, a[:, cols.index("type")].astype(int), a[:, [cols.index(c) for c in "xyz"]], L


def main():
    os.makedirs(OUT, exist_ok=True)
    bins = np.linspace(0.5, 4.0, 141); r = 0.5 * (bins[1:] + bins[:-1])
    hcl = np.zeros(len(r)); ho = np.zeros(len(r))
    res, skipped = {}, []
    for rj in sorted(glob.glob(os.path.join(TREE, "1-1.*", "T*", "r*", "run.json"))):
        d = os.path.dirname(rj)
        meta = json.load(open(rj))
        key = os.path.relpath(d, TREE)
        dump = os.path.join(d, "dump.lammpstrj")
        if meta.get("status") != "complete" or not os.path.exists(dump):
            skipped.append(key); continue
        per = []
        for step, t, x, L in frames(dump):
            c, ncl, no = classify(t, x, L, RC_CL, RC_O)
            nal = sum(c.values())
            per.append(dict(step=step, species={k: v / nal for k, v in c.items()},
                            mean_ncl=float(ncl.mean()), mean_no=float(no.mean())))
            al, cl, o = (np.where(t == k)[0] for k in (1, 2, 6))
            hcl += np.histogram(pair_dist(x[al], x[cl], L).ravel(), bins)[0]
            ho += np.histogram(pair_dist(x[al], x[o], L).ravel(), bins)[0]
        if not per:
            skipped.append(key); continue
        allsp = Counter()
        for p in per:
            for k, v in p["species"].items():
                allsp[k] += v / len(per)
        res[key] = dict(comp=meta["comp"], T=int(meta["T"]), n_frames=len(per),
                        start=per[0], end=per[-1],
                        mean=dict(species=dict(allsp), mean_ncl=float(np.mean([p["mean_ncl"] for p in per])),
                                  mean_no=float(np.mean([p["mean_no"] for p in per]))),
                        n_o_series=[p["mean_no"] for p in per])
    shell = 4 * np.pi * r ** 2 * np.diff(bins)
    gcl, go = hcl / shell, ho / shell
    pk_cl, pk_o = r[np.argmax(gcl)], r[np.argmax(go)]
    at_cl = gcl[np.argmin(abs(r - RC_CL))] / gcl.max(); at_o = go[np.argmin(abs(r - RC_O))] / go.max()
    print(f"pooled RDF first peaks: Al-Cl {pk_cl:.2f} A, Al-O {pk_o:.2f} A; g(rc)/g(peak): Al-Cl {at_cl:.4f}, Al-O {at_o:.4f}")
    print(f"{len(res)} runs; skipped (not complete / no dump): {skipped}")
    json.dump(dict(cutoffs=dict(Al_Cl=RC_CL, Al_O=RC_O),
                   rdf_check=dict(peak_Al_Cl=float(pk_cl), peak_Al_O=float(pk_o),
                                  g_at_rc_over_peak_Al_Cl=float(at_cl), g_at_rc_over_peak_Al_O=float(at_o)),
                   runs=res, skipped=skipped),
              open(os.path.join(OUT, "speciation_census_v3.json"), "w"), indent=1)
    groups = {}
    for v in res.values():
        groups.setdefault((v["comp"], v["T"]), []).append(v)
    lines = ["| Comp. | T (K) | runs | state | ⟨n_Cl⟩ | ⟨n_O⟩ | Al fraction by species |",
             "|---|---|---|---|---|---|---|"]
    for (comp, T) in sorted(groups):
        vs = groups[(comp, T)]
        for state in ("start", "end", "mean"):
            tot = Counter()
            for v in vs:
                for k, fr in v[state]["species"].items():
                    tot[k] += fr / len(vs)
            sp = ", ".join(f"{k} {100 * fr:.0f}%" for k, fr in tot.most_common() if fr >= 0.02)
            lab = {"start": "start", "end": "end", "mean": "all frames"}[state]
            lines.append(f"| {comp.replace('-', ':', 1)} | {T} | {len(vs)} | {lab} | "
                         f"{np.mean([v[state]['mean_ncl'] for v in vs]):.2f} | "
                         f"{np.mean([v[state]['mean_no'] for v in vs]):.2f} | {sp} |")
            print(lines[-1])
    open(os.path.join(OUT, "speciation_census_v3.md"), "w").write(
        "\n".join(lines) + f"\n\nCutoffs: Al–Cl {RC_CL:.2f} Å, Al–O {RC_O:.2f} Å (pooled RDF first peaks {pk_cl:.2f} and "
        f"{pk_o:.2f} Å; g at the cutoff / g at the peak = {at_cl:.4f} and {at_o:.4f}). Species counted per Al atom; Al "
        "joined through shared Cl form one cluster. 'start' = first production frame, 'end' = last, 'all frames' = "
        "mean over every 2.5 ps frame of the production. Averages over the complete runs of each group.\n")


if __name__ == "__main__":
    main()
