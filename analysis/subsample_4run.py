#!/usr/bin/env python3
"""subsample_4run.py (2026-12-20): how far a composition ratio of eta(t_max) from only four runs per composition
can stray from the twelve-run value. All C(12,4) subsets per composition, every pairing; 300 and 500 K (n = 12).
Campaign from ANALYSIS_CAMPAIGN (default v3 here). Output: <OUT>/subsample_4run.{md,json}."""
import itertools, json, os
import numpy as np
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
import reanalysis_eta_v2 as R

G = {(g["comp"], g["T_nom"]): g for g in json.load(open(os.path.join(R.OUT, "reanalysis_v2.json")))["groups"]}
rows, out = [], {}
for T in (300, 500):
    a, b = (np.asarray(G[(c, T)]["eta_rep_obs"], float) for c in ("1:1.3", "1:1.5"))
    ma = np.array([a[list(s)].mean() for s in itertools.combinations(range(len(a)), 4)])
    mb = np.array([b[list(s)].mean() for s in itertools.combinations(range(len(b)), 4)])
    r = (mb[None, :] / ma[:, None]).ravel()
    res = {"n": [len(a), len(b)], "ratio_all": b.mean() / a.mean(), "p05": np.percentile(r, 5), "p95": np.percentile(r, 95),
           "frac_outside_0.67_1.5": float(np.mean((r < 1 / 1.5) | (r > 1.5))), "frac_outside_0.5_2": float(np.mean((r < 0.5) | (r > 2)))}
    out[T] = res
    rows.append(f"| {T} | {res['ratio_all']:.2f} | {res['p05']:.2f}–{res['p95']:.2f} | {100*res['frac_outside_0.67_1.5']:.0f}% | {100*res['frac_outside_0.5_2']:.0f}% |")
md = ["| T_nom (K) | η(t_max) ratio 1.5/1.3, all 12 runs | 4-run ratio, 5–95th percentile | outside 0.67–1.5 | outside 0.5–2 |",
      "|---|---|---|---|---|", *rows, "",
      "Ratio of replica-mean η(t_max), 1:1.5 over 1:1.3, for every pair of 4-run subsets (495 × 495)."]
open(os.path.join(R.OUT, "subsample_4run.md"), "w").write("\n".join(md) + "\n")
json.dump(out, open(os.path.join(R.OUT, "subsample_4run.json"), "w"), indent=1)
print("\n".join(md))
