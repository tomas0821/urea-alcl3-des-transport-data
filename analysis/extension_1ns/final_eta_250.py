"""Full paper pipeline (reanalysis_eta_v2.analyze_group, unchanged) at a 250 ps window (= T_run/4, the ratio used at
300 K: 62.5 ps of 250 ps runs), 1:1.3 at 500 K, twelve 1 ns runs (2026-12-30).

The merged shear_corr.dat stops at 125 ps, so the SACF is rebuilt from shear_pressures.dat (every 100 steps = 2.5 fs;
FFT ACF per component, not mean-subtracted, as ave/correlate) and written in the ave/correlate layout to
results_rerun/tree250/T500/rNN/shear_corr.dat; log, msd and dump are linked from data/. Fits use every 4th lag (10 fs, as the paper's
SUB = 40 at 0.25 fs). At 125 ps this route gives the same eta(t_max) as the 0.25 fs SACF (17.0, final_eta.log).
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)          # ROOT = analysis/
DATA = os.path.normpath(os.path.join(ROOT, "..", "md", "extension_1ns", "1-1.3", "T500"))  # the 1 ns runs
OUTD = os.path.join(HERE, "results_rerun"); os.makedirs(OUTD, exist_ok=True)
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
os.environ["REANALYSIS_OUT"] = os.path.join(OUTD, "ra_out_250")   # bootstrap cache: copy results/ra_out_250/ here to reuse it
os.makedirs(os.environ["REANALYSIS_OUT"], exist_ok=True)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import reanalysis_eta_v2 as R

COMP, T, W, NEVERY = "1:1.3", 500, 250.0, 100
TREE = os.path.join(OUTD, "tree250")
s = R.SYSTEMS[COMP]; labels = list(s["replica_groups"][T]); V = s["L"] ** 3
L = int(round(W / (NEVERY * R.dt)))


def acf(x):
    n = len(x); f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:L + 1] / (n - np.arange(L + 1))


runs = []
for lab in labels:
    r = lab.split("/")[1]; d = os.path.join(TREE, "T500", r); os.makedirs(d, exist_ok=True)
    for f in ("log.lammps", "msd.dat", "dump.lammpstrj", "run.json"):
        if not os.path.exists(os.path.join(d, f)):
            os.symlink(os.path.join(DATA, r, f), os.path.join(d, f))
    out = os.path.join(d, "shear_corr.dat")
    if not os.path.exists(out):
        P = np.loadtxt(os.path.join(DATA, r, "shear_pressures.dat"), comments="#")
        assert len(P) == 400001 and np.all(np.diff(P[:, 0]) == NEVERY), r
        C = [acf(P[:, k]) for k in (1, 2, 3)]
        idx = np.arange(L + 1)
        with open(out, "w") as fh:
            fh.write("# rebuilt from shear_pressures.dat (2.5 fs), final_eta_250.py\n# Timestep Number-of-time-windows\n"
                     "# Index TimeDelta Ncount v_pxy*v_pxy v_pxz*v_pxz v_pyz*v_pyz\n")
            fh.write(f"40000000 {L + 1}\n")
            np.savetxt(fh, np.column_stack([idx + 1, idx * NEVERY, len(P) - idx, C[0], C[1], C[2]]),
                       fmt=["%d", "%d", "%d", "%.6g", "%.6g", "%.6g"])
    rj = json.load(open(os.path.join(DATA, r, "run.json")))
    runs.append(dict(label=lab, t_run=1000.0, corr_window_ps=W, start_state=rj["start_state"]))
R.SYSTEMS[COMP] = dict(s, data_dir=TREE, runs={T: runs})
R.SUB = 4
g = R.analyze_group(COMP, T, TREE, labels, V)
keys = ("n", "T_eff", "t_max", "T_run", "eta_obs", "eta_obs_se", "eta_inf", "eta_se", "rel_se", "eta_se_src",
        "rel_se_theory", "rel_se_emp", "rel_se_anneal", "rel_se_boot", "flag", "t_over_tau", "eta_single",
        "eta_tcut06", "eta_candidates", "eta_model_sys", "eta_zom_b1", "tau2_b1", "zom", "eta_boot",
        "fit_start_scan", "eta_rep_obs", "eta_rep_inf", "D", "D_se", "D_single", "D_alt", "D_species")
res = {k: g.get(k) for k in keys}
json.dump(res, open(os.path.join(OUTD, "final_eta_250.json"), "w"), indent=1, default=float)
print(f"250 ps window: eta(t_max) {g['eta_obs']:.1f} ± {g['eta_obs_se']:.1f}; fit {g['eta_inf']:.1f} ± {g['eta_se']:.1f} "
      f"({g['eta_se_src']}); tau2 {g['zom']['tau2']:.1f} ps, t/tau2 {g['t_over_tau']:.2f}, {g['flag']}; "
      f"model range {min(g['eta_candidates']):.1f}-{max(g['eta_candidates']):.1f}; fit-start scan "
      + " / ".join(f"{x['eta_inf']:.1f}" for x in g.get("fit_start_scan", [])))
print(f"D (paper's multi-origin method on 1 ns, lags 250-500 ps): {g['D']:.4f} ± {g['D_se']:.4f}; "
      f"D_alt (100-500 ps) {g['D_alt']:.4f}; single-origin {g['D_single']:.4f}")
