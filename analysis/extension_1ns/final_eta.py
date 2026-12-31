"""Final Green-Kubo viscosity of the 1 ns extension, 1:1.3 at 500 K (2026-12-30).

All 12 runs merged on the cluster (run.json status complete, merge_flags [], 40,000,000 steps each). Inputs pulled
to md/extension_1ns/1-1.3/T500/rNN/: shear_corr.dat (merge_pieces.py: SACF computed offline over the 8 joined pieces, 125 ps window,
0.25 fs lags, same format as ave/correlate), log.lammps (joined thermo, for T_eff), msd.dat, run.json.

Runs the paper's own group analysis (reanalysis_eta_v2.analyze_group: ZOM b = 1/2 fit, model systematic,
replica SEM / GK noise / anneal SE / replica bootstrap, fit-start scan) unchanged, on these files, for SACF
windows of 25 ps (the paper's window, now with 8x the data) up to 125 ps (the merged window).
Only in memory: SYSTEMS['1:1.3'] points at this folder, t_run = 1000 ps, corr_window_ps = the window used,
and D uses the single-origin msd.dat (no dumps pulled; D is not the point here). Paper files are not touched.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)          # ROOT = analysis/
DATA = os.path.normpath(os.path.join(ROOT, "..", "md", "extension_1ns", "1-1.3", "T500"))  # the 1 ns runs
OUTD = os.path.join(HERE, "results_rerun"); os.makedirs(OUTD, exist_ok=True)
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
os.environ["REANALYSIS_OUT"] = os.path.join(OUTD, "ra_out")   # bootstrap cache: copy results/ra_out/ here to reuse it
os.makedirs(os.environ["REANALYSIS_OUT"], exist_ok=True)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import reanalysis_eta_v2 as R

COMP, T = "1:1.3", 500
TREE = os.path.dirname(DATA)                                      # tree layout <TREE>/T500/rNN

s = R.SYSTEMS[COMP]
labels = list(s["replica_groups"][T])
V = s["L"] ** 3
paper = [g for g in json.load(open(os.path.join(ROOT, "results", "reanalysis_v2.json")))["groups"]
         if g["comp"] == COMP and g["T_nom"] == T][0]

_orig_read = R.read_sacf_last_block
WIN = {"ps": None}


def read_window(path):
    blk = _orig_read(path)
    if WIN["ps"] is None:
        return blk
    k = int(round(WIN["ps"] / (blk[1, 1] * R.dt)))               # lags are 10 steps = 0.25 fs
    return blk[:k + 1]


R.read_sacf_last_block = read_window
R.D_METHOD = "single_origin"

runs = []
for lab in labels:
    rj = json.load(open(os.path.join(DATA, lab.split("/")[1], "run.json")))
    assert rj["status"] == "complete" and rj["merge_flags"] == [] and rj["prod_steps_joined"] == 40_000_000, lab
    runs.append(dict(label=lab, t_run=1000.0, corr_window_ps=None, start_state=rj["start_state"]))
R.SYSTEMS[COMP] = dict(s, data_dir=TREE, runs={T: runs})

out = {"paper": {k: paper[k] for k in ("t_max", "T_run", "eta_obs", "eta_inf", "eta_se", "rel_se", "eta_se_src",
                                         "flag", "t_over_tau", "eta_candidates", "eta_model_sys", "T_eff")}}
keys = ("n", "T_eff", "t_max", "T_run", "eta_obs", "eta_obs_se", "eta_inf", "eta_se", "rel_se", "eta_se_src",
        "rel_se_theory", "rel_se_emp", "rel_se_anneal", "rel_se_boot", "flag", "t_over_tau", "eta_single",
        "eta_tcut06", "eta_candidates", "eta_model_sys", "eta_zom_b1", "tau2_b1", "zom", "eta_boot",
        "fit_start_scan", "eta_rep_obs", "eta_rep_inf", "unit_check", "D", "D_se", "b_fitted")
print(f"paper (125 ps runs, 25 ps window): eta = {paper['eta_inf']:.1f} ± {paper['eta_se']:.1f} "
      f"({paper['eta_se_src']}), eta(t_max) {paper['eta_obs']:.1f}, t/tau2 {paper['t_over_tau']:.2f}, {paper['flag']}, "
      f"model range {min(paper['eta_candidates']):.1f}-{max(paper['eta_candidates']):.1f}")
print(f"{'window':>7} {'eta(tmax)':>13} {'eta_inf':>15} {'SE src':>16} {'tau2':>6} {'t/tau2':>6}  class         "
      f"model range   fit-start scan (0.1/0.5/1 ps)")
for w in (25.0, 40.0, 62.5, 100.0, 125.0):
    WIN["ps"] = w
    for r in runs:
        r["corr_window_ps"] = w
    g = R.analyze_group(COMP, T, TREE, labels, V)
    out[str(w)] = {k: g.get(k) for k in keys}
    fs = " / ".join(f"{x['eta_inf']:.1f}" for x in g.get("fit_start_scan", []))
    print(f"{w:7.1f} {g['eta_obs']:6.1f} ± {g['eta_obs_se']:4.1f} {g['eta_inf']:7.1f} ± {g['eta_se']:4.1f} "
          f"{g['eta_se_src']:>16} {g['zom']['tau2']:6.1f} {g['t_over_tau']:6.2f}  {g['flag']:12s} "
          f"{min(g['eta_candidates']):5.1f}-{max(g['eta_candidates']):5.1f}   {fs}")
g = out["125.0"]
print(f"\nT_eff (1 ns mean over runs) {g['T_eff']:.2f} K; replica eta(125 ps): "
      + " ".join(f"{x:.1f}" for x in g["eta_rep_obs"]))
print(f"D (single-origin msd.dat, 500-1000 ps fit; aside, not the paper's multi-origin D): "
      f"{g['D']:.4f} ± {g['D_se']:.4f} A^2/ps (paper, 125 ps runs: {paper.get('D', float('nan')):.4f})")
json.dump(out, open(os.path.join(OUTD, "final_eta.json"), "w"), indent=1, default=float)
