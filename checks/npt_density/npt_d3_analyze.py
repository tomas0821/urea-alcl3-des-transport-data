#!/usr/bin/env python3
"""F018 (2026-12-21): density at 1 bar of the production potential + D3(BJ) applied during the run (d3/runs/<comp>/T300,
npt_d3.in, 0.5 fs). Mean density over the second half with a 5-block SE, drift (last quarter minus third quarter), committee
force deviation against production r01, intact urea per frame. Also the timestep control: density during the 10 ps ramp at
0.025 fs (1-1.3/T300_ramp_dt0.025) against 0.5 fs (runs/1-1.3/T300). Writes npt_d3_density.{md,json}."""
import json, os
import numpy as np
from npt_analyze import urea_ok, FIXED, PROD
HERE = os.path.dirname(os.path.abspath(__file__))


def rows(p, ncol):
    r = {}
    for l in open(p):
        s = l.split()
        if len(s) == ncol:
            try: r[int(s[0])] = [float(x) for x in s[1:]]
            except ValueError: pass
    return np.array([[k] + r[k] for k in sorted(r)])


res, L = [], ["| Composition | status | ps | ρ, second half (g/cm³) | vs experimental | drift (g/cm³) | P (bar) | T (K) | max force dev. mean / max (production) (eV/Å) | intact urea, min |", "|---|---|---|---|---|---|---|---|---|---|"]
for c in ("1-1.3", "1-1.5"):
    d = os.path.join(HERE, "d3", "runs", c, "T300")
    if not os.path.exists(d + "/log.lammps"): continue
    t = rows(d + "/log.lammps", 8); ps = t[:, 0] * 5e-4; m = len(t); w = t[m // 2:]; bl = [x.mean() for x in np.array_split(w[:, 7], 5)]
    st = open(d + "/status.txt").read().strip() if os.path.exists(d + "/status.txt") else "running"
    dv = np.genfromtxt(d + "/devi.out", usecols=(4,), invalid_raise=False); pv = np.loadtxt(os.path.join(PROD, c, "T300", "r01", "devi.out"), usecols=(4,))
    u = urea_ok(d + "/dump.lammpstrj")
    r = dict(comp=c, status=st, ps=float(ps[-1]), rho=float(w[:, 7].mean()), rho_se=float(np.std(bl, ddof=1) / 5 ** .5), rel=float(w[:, 7].mean() / FIXED[c] - 1),
             drift=float(t[3 * m // 4:, 7].mean() - t[m // 2:3 * m // 4, 7].mean()), P=float(w[:, 2].mean()), T=float(w[:, 1].mean()),
             devi=float(dv.mean()), devi_max=float(dv.max()), devi_prod=float(pv.mean()), devi_prod_max=float(pv.max()), urea_min=min(x[1] for x in u), urea_n=u[0][2],
             rho_t=[[float(a), float(b)] for a, b in zip(ps[::25], t[::25, 7])])
    res.append(r)
    L.append(f"| {c} | {st[:22]} | {r['ps']:.1f} | {r['rho']:.4f} ± {r['rho_se']:.4f} | {100*r['rel']:+.1f}% | {r['drift']:+.4f} | {r['P']:.0f} | {r['T']:.0f} | {r['devi']:.3f} / {r['devi_max']:.3f} ({r['devi_prod']:.3f} / {r['devi_prod_max']:.3f}) | {r['urea_min']}/{r['urea_n']} |")
ctl = os.path.join(HERE, "runs", "1-1.3", "T300_ramp_dt0.025", "log.lammps")
if os.path.exists(ctl):
    a = rows(os.path.join(HERE, "runs", "1-1.3", "T300", "log.lammps"), 7); b = rows(ctl, 7); pa, pb = a[:, 0] * 5e-4, b[:, 0] * 2.5e-5
    L += ["", "Timestep control, 1:1.3 300 K without D3, pressure ramp to 1 bar over 10 ps: density (g/cm³), mean over ±0.25 ps", "", "| t (ps) | 0.5 fs | 0.025 fs |", "|---|---|---|"]
    cmp = []
    for tt in (1, 2.5, 5, 7.5, 9, 10, 11):
        ka, kb = abs(pa - tt) <= .25, abs(pb - tt) <= .25
        if ka.sum() and kb.sum():
            cmp.append([tt, float(a[ka, 6].mean()), float(b[kb, 6].mean())]); L.append(f"| {tt} | {cmp[-1][1]:.3f} | {cmp[-1][2]:.3f} |")
    res.append(dict(control=cmp, control_ps=float(pb[-1])))
json.dump(res, open(os.path.join(HERE, "npt_d3_density.json"), "w"), indent=1)
open(os.path.join(HERE, "npt_d3_density.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
