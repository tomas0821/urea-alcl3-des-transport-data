#!/usr/bin/env python3
"""Species D at 900 K, 0.5 fs vs 0.025 fs (2026-12-22, cross-model F020). Same runs and readers as prod05_compare.py
(reanalysis_eta_v2.replica_D_multi: multi-origin MSD over lags 1/4-1/2 of the run, per species Al, Cl, urea C).
Writes prod05_species.{md,json}: D(1:1.5)/D(1:1.3) per species at each timestep, Welch p on the replica D."""
import json, os, sys
import numpy as np
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import reanalysis_eta_v2 as R
from scipy import stats

SETS = {"0.025 fs": (os.path.join(ROOT, "production_v3"), 0.000025), "0.5 fs": (os.path.join(HERE, "prod05"), 0.0005)}
LABELS = [f"T900/r{i:02d}" for i in range(1, 5)]
D = {}
for name, (root, dt) in SETS.items():
    R.dt = dt
    for comp in ("1:1.3", "1:1.5"):
        info = [R.replica_D_multi(os.path.join(root, comp.replace(":", "-")), l) for l in LABELS]
        D[(name, comp)] = {"all": [x["D"] for x in info], **{s: [x["D_species"][s] for x in info] for s in R.SPECIES}}
rows = ["| Timestep | species | D 1:1.3 (Å²/ps) | D 1:1.5 (Å²/ps) | ratio 1.5/1.3 | Welch p |", "|---|---|---|---|---|---|"]
out = {}
for name in SETS:
    for s in ["all"] + list(R.SPECIES):
        a, b = np.array(D[(name, "1:1.3")][s]), np.array(D[(name, "1:1.5")][s])
        p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
        out[f"{name} {s}"] = dict(D13=a.tolist(), D15=b.tolist(), ratio=float(b.mean() / a.mean()), welch_p=p)
        rows.append(f"| {name} | {s} | {a.mean():.4f} ± {a.std(ddof=1)/2:.4f} | {b.mean():.4f} ± {b.std(ddof=1)/2:.4f} | "
                    f"{b.mean()/a.mean():.2f} | {p:.3f} |")
open(os.path.join(HERE, "prod05_species.md"), "w").write("900 K, four runs per composition (r01-r04, same start states at both "
    "timesteps); ± replica SEM.\n\n" + "\n".join(rows) + "\n")
json.dump(out, open(os.path.join(HERE, "prod05_species.json"), "w"), indent=1)
print("\n".join(rows))
