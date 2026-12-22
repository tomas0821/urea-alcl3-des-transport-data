#!/usr/bin/env python3
"""Companion to prod05_compare.py (2026-12-21): static properties of the 900 K group at 0.5 fs against 0.025 fs, per
replica (125 ps each, n = 4 + 4, Welch tests), and the pooled D ratio with its t-based 95% interval. Shear stress is
sampled every 2.5 fs and the committee deviation every 100 fs in both sets. Writes prod05_static.{md,json}."""
import json, os
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SETS = {"0.025": os.path.join(ROOT, "production_v3"), "0.5": os.path.join(HERE, "prod05")}
NAT = {"1-1.3": 1056, "1-1.5": 1120}
KEYS = ["T (K)", "PE (meV/atom)", "P (kbar)", "shear SD (kbar)", "max force dev. (eV/A)"]


def thermo(p):
    out = []
    for line in open(p):
        s = line.split()
        if len(s) == 6:
            try: out.append([int(s[0])] + [float(x) for x in s[1:]])
            except ValueError: pass
    return np.array(out)


res, L = {}, ["| Comp. | quantity | 0.025 fs | 0.5 fs | difference | Welch p |", "|---|---|---|---|---|---|"]
for c, n in NAT.items():
    q = {}
    for name, root in SETS.items():
        rows = []
        for i in range(1, 5):
            d = os.path.join(root, c, "T900", f"r{i:02d}")
            t = thermo(os.path.join(d, "log.lammps"))
            S = np.loadtxt(os.path.join(d, "shear_pressures.dat"), comments="#")[:, 1:4]
            dv = np.loadtxt(os.path.join(d, "devi.out"), usecols=(0, 4))
            rows.append([t[:, 1].mean(), 1e3 * t[:, 3].mean() / n, t[:, 2].mean() / 1e3, S.std() / 1e3, dv[:, 1].mean()])
        q[name] = np.array(rows)
    res[c] = {}
    for k, key in enumerate(KEYS):
        a, b = q["0.025"][:, k], q["0.5"][:, k]
        p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
        se = float(np.hypot(a.std(ddof=1), b.std(ddof=1)) / 2)
        res[c][key] = dict(a=a.tolist(), b=b.tolist(), diff=float(b.mean() - a.mean()), se=se, rel=float(b.mean() / a.mean() - 1), p=p)
        L.append(f"| {c} | {key} | {a.mean():.3f} | {b.mean():.3f} | {b.mean()-a.mean():+.3f} ± {se:.3f} ({100*(b.mean()/a.mean()-1):+.2f}%) | {p:.2f} |")
J = json.load(open(os.path.join(HERE, "prod05_compare.json")))
la = [np.log(J[c]["0.025 fs"]["D_rep"]) for c in J]; lb = [np.log(J[c]["0.5 fs"]["D_rep"]) for c in J]
df = 12; s2 = sum(((x - x.mean()) ** 2).sum() for x in la + lb) / df
d = np.mean([y.mean() - x.mean() for x, y in zip(la, lb)]); se = np.sqrt(s2 * (1 / 4 + 1 / 4) / 2); tc = stats.t.ppf(0.975, df)
res["pooled_D_ratio"] = dict(ratio=float(np.exp(d)), lo=float(np.exp(d - tc * se)), hi=float(np.exp(d + tc * se)), p=float(2 * stats.t.sf(abs(d / se), df)))
L.append(f"\nD(0.5 fs)/D(0.025 fs), both compositions pooled: {np.exp(d):.3f}, 95% CI {np.exp(d-tc*se):.3f}-{np.exp(d+tc*se):.3f}, p = {res['pooled_D_ratio']['p']:.2f}")
for name in ("0.025 fs", "0.5 fs"):
    a, b = (np.array(J[c][name]["D_rep"]) for c in ("1:1.3", "1:1.5"))
    L.append(f"D(1:1.5)/D(1:1.3) at 900 K, {name}: {b.mean()/a.mean():.2f} (Welch p = {stats.ttest_ind(b, a, equal_var=False).pvalue:.2f}); replicas {np.round(a,4).tolist()} / {np.round(b,4).tolist()}")
json.dump(res, open(os.path.join(HERE, "prod05_static.json"), "w"), indent=1)
open(os.path.join(HERE, "prod05_static.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
