#!/usr/bin/env python3
"""0.5 fs production check (2026-12-21): the 900 K group of each composition run again at 0.5 fs (array 153404,
prod05/<comp>/T900/r01-r04, each from the same equilibrated state as the 0.025 fs production replica of the same
number) against the 0.025 fs production group. Uses the pipeline's own readers and fits (reanalysis_eta_v2, v3
campaign settings: multi-origin D over lags 1/4-1/2 of the run, ZOM fit at b = 1/2), with dt and the fit
subsampling set per data set so the fit uses eta(t) every 10 fs in both. Writes prod05_compare.{md,json}."""
import json, os, sys
import numpy as np
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import reanalysis_eta_v2 as R
from scipy import stats

SETS = {"0.025 fs": (os.path.join(ROOT, "production_v3"), 0.000025, 40),
        "0.5 fs": (os.path.join(HERE, "prod05"), 0.0005, 20)}
LABELS = [f"T900/r{i:02d}" for i in range(1, 5)]
res, L = {}, []
for comp in ("1:1.3", "1:1.5"):
    folder = comp.replace(":", "-"); Lb = R.CAMPAIGN["systems"][comp]["L"]; V = Lb ** 3
    res[comp] = {}
    for name, (root, dt, sub) in SETS.items():
        R.dt, R.SUB = dt, sub
        d = os.path.join(root, folder)
        reps = [R.replica_eta_running(d, l, V) for l in LABELS]
        t = reps[0][0]; E = np.array([r[1] for r in reps]); Teff = [r[2] for r in reps]
        fits = R.fit_models(t, E.mean(0), R.B_FIXED)
        Dinfo = [R.replica_D_multi(d, l) for l in LABELS]
        D = np.array([x["D"] for x in Dinfo])
        res[comp][name] = dict(t_max=float(t[-1]), T_eff=Teff, eta_tmax_rep=E[:, -1].tolist(), eta_tmax=float(E[:, -1].mean()),
                               eta_tmax_se=float(E[:, -1].std(ddof=1) / 2), eta_fit=float(fits["zom"]["eta_inf"]),
                               tau2=float(fits["zom"]["tau2"]), D_rep=D.tolist(), D=float(D.mean()), D_se=float(D.std(ddof=1) / 2),
                               D_R2=[x["R2"] for x in Dinfo], frames_vs_msd_dat=[x["frames_vs_msd_dat"] for x in Dinfo])
    a, b = res[comp]["0.025 fs"], res[comp]["0.5 fs"]
    lrD = np.log(np.array(b["D_rep"]) / np.array(a["D_rep"])); lrE = np.log(np.array(b["eta_tmax_rep"]) / np.array(a["eta_tmax_rep"]))
    welchD = stats.ttest_ind(b["D_rep"], a["D_rep"], equal_var=False)
    res[comp]["ratio"] = dict(D=b["D"] / a["D"], D_se=b["D"] / a["D"] * np.hypot(a["D_se"] / a["D"], b["D_se"] / b["D"]), D_welch_p=float(welchD.pvalue),
                              D_paired_logratio=lrD.tolist(), eta_tmax=b["eta_tmax"] / a["eta_tmax"],
                              eta_tmax_se=b["eta_tmax"] / a["eta_tmax"] * np.hypot(a["eta_tmax_se"] / a["eta_tmax"], b["eta_tmax_se"] / b["eta_tmax"]),
                              eta_welch_p=float(stats.ttest_ind(b["eta_tmax_rep"], a["eta_tmax_rep"], equal_var=False).pvalue),
                              eta_fit=b["eta_fit"] / a["eta_fit"])
L = ["| Comp. | dt | T_eff (K) | D (Å²/ps) | η(t_max) (mPa·s) | η fit (mPa·s), τ₂ (ps) |", "|---|---|---|---|---|---|"]
for comp, v in res.items():
    for name in SETS:
        x = v[name]
        L.append(f"| {comp} | {name} | {np.mean(x['T_eff']):.0f} | {x['D']:.4f} ± {x['D_se']:.4f} | {x['eta_tmax']:.2f} ± {x['eta_tmax_se']:.2f} | {x['eta_fit']:.2f}, {x['tau2']:.2f} |")
    r = v["ratio"]
    L.append(f"| {comp} | 0.5/0.025 | | {r['D']:.3f} ± {r['D_se']:.3f} (Welch p = {r['D_welch_p']:.2f}) | {r['eta_tmax']:.2f} ± {r['eta_tmax_se']:.2f} (p = {r['eta_welch_p']:.2f}) | {r['eta_fit']:.2f} |")
json.dump(res, open(os.path.join(HERE, "prod05_compare.json"), "w"), indent=1)
open(os.path.join(HERE, "prod05_compare.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
