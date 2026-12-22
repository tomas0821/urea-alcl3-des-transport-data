#!/usr/bin/env python3
"""F018 (2026-12-21): density of the production potential at 1 bar from npt.in runs (runs/<comp>/T<T>[_dt0.025]).
Mean density over the second half of the 1-bar hold with a 5-block SE, its drift (last quarter minus second-last
quarter of the hold), committee force deviation against production r01, and intact urea per stored frame (criteria of
SM S3: two N within 1.8 A and one O within 1.7 A of C, two H within 1.4 A of each N). Writes npt_density.{md,json}."""
import glob, json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PROD = os.path.join(HERE, "..", "production_v3")
FIXED = {"1-1.3": 1.607, "1-1.5": 1.625}      # g/cm3, production cells (= Liu et al. at 298 K within 0.3%)
AL, CL, C, H, N, O = range(1, 7)


def thermo(p):
    rows = {}
    for l in open(p):
        s = l.split()
        if len(s) == 7:
            try: rows[int(s[0])] = [float(x) for x in s[1:]]
            except ValueError: pass
    k = sorted(rows); return np.array([[i] + rows[i] for i in k])


def urea_ok(p):
    out = []
    with open(p) as f:
        while True:
            l = f.readline()
            if not l: break
            st = int(f.readline()); f.readline(); n = int(f.readline()); f.readline()
            b = np.array([[float(x) for x in f.readline().split()[:2]] for _ in range(3)]); f.readline()
            lines = [f.readline() for _ in range(n)]
            if not lines[-1].strip(): break
            a = np.loadtxt(lines); L = b[:, 1] - b[:, 0]; ty = a[:, 1].astype(int); X = a[:, 2:5]
            def near(i, t, r):
                d = X[ty == t] - X[i]; d -= L * np.round(d / L); return np.where(ty == t)[0][(d ** 2).sum(1) < r * r]
            ok = 0; ic = np.where(ty == C)[0]
            for i in ic:
                nn = near(i, N, 1.8); ok += len(nn) == 2 and len(near(i, O, 1.7)) == 1 and all(len(near(j, H, 1.4)) == 2 for j in nn)
            out.append((st, ok, len(ic)))
    return out


def main():
    res = []
    for d in sorted(glob.glob(os.path.join(HERE, "runs", "*", "T*"))):
        if "ramp" in d: continue  # timestep control, analysed in npt_d3_analyze.py
        comp = os.path.basename(os.path.dirname(d)); T = int(re.match(r"T(\d+)", os.path.basename(d)).group(1)); fine = "dt0.025" in d
        t = thermo(os.path.join(d, "log.lammps")); ps = t[:, 0] * (0.025e-3 if fine else 0.5e-3); t0 = 0 if fine else 10.0
        hold = ps > t0
        r = dict(comp=comp, T=T, dt_fs=0.025 if fine else 0.5, ps=float(ps[-1]), status=open(os.path.join(d, "status.txt")).read().strip() if os.path.exists(os.path.join(d, "status.txt")) else "running")
        if hold.sum() > 40:
            h = t[hold]; m = len(h); w = h[m // 2:]; bl = [x.mean() for x in np.array_split(w[:, 6], 5)]
            r.update(rho=float(w[:, 6].mean()), rho_se=float(np.std(bl, ddof=1) / 5 ** .5), window_ps=float(ps[-1] - ps[hold][m // 2]), P_bar=float(w[:, 2].mean()), T_K=float(w[:, 1].mean()),
                     drift=float(h[3 * m // 4:, 6].mean() - h[m // 2:3 * m // 4, 6].mean()), rel_fixed=float(w[:, 6].mean() / FIXED[comp] - 1))
        dv = np.genfromtxt(os.path.join(d, "devi.out"), usecols=(0, 4), invalid_raise=False); k = dv[:, 0] >= dv[-1, 0] / 2
        pv = np.loadtxt(os.path.join(PROD, comp, f"T{T}", "r01", "devi.out"), usecols=(4,))
        u = urea_ok(os.path.join(d, "dump.lammpstrj"))
        r.update(devi_mean=float(dv[k, 1].mean()), devi_max=float(dv[:, 1].max()), devi_mean_prod=float(pv.mean()), devi_max_prod=float(pv.max()), urea_min=min(x[1] for x in u), urea_n=u[0][2], frames=len(u))
        res.append(r)
    json.dump(res, open(os.path.join(HERE, "npt_density.json"), "w"), indent=1)
    L = ["| Run | dt (fs) | status | ρ at 1 bar (g/cm³) | vs fixed density | drift (g/cm³) | P (bar) | T (K) | max force dev. mean / max (production) (eV/Å) | intact urea, min |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        x = (f"{r['rho']:.4f} ± {r['rho_se']:.4f} (last {r['window_ps']:.0f} ps) | {100*r['rel_fixed']:+.1f}% | {r['drift']:+.4f} | {r['P_bar']:.0f} | {r['T_K']:.0f}" if "rho" in r else "| | | | ")
        L.append(f"| {r['comp']} {r['T']} K | {r['dt_fs']} | {r['status'][:20]} {r['ps']:.0f} ps | {x} | {r['devi_mean']:.3f} / {r['devi_max']:.3f} ({r['devi_mean_prod']:.3f} / {r['devi_max_prod']:.3f}) | {r['urea_min']}/{r['urea_n']} |")
    open(os.path.join(HERE, "npt_density.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
