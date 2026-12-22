"""
firstzero_pressure.py  (2026-12-20)

Two numbers per (composition, T) group that make_all.sh does not produce, for the campaign chosen by
ANALYSIS_CAMPAIGN (v3 -> reanalysis_v3/, n12 -> reanalysis_v2/ or REANALYSIS_OUT):

1. First-zero truncation (manuscript Section 3.1): the time t0 at which the shear-stress autocorrelation
   function (mean of xy, xz, yz; LAMMPS ave/correlate, last running-average block) first crosses zero, and
   eta(t0), the Green-Kubo integral up to t0. Given for each replica (range) and for the replica-mean SACF,
   with the ratios eta(t_max)/eta(t0) and eta_fit/eta(t0), where eta(t_max) and eta_fit are the group values
   of reanalysis_eta_v2.py (reanalysis_v2.json).
2. Pressure: mean of the thermo `press` column (bar, total pressure) over the production log of each
   replica; group mean and replica range in kbar.

Same readers and units as reanalysis_eta_v2.py (imported). Runs locally; read-only on the run data.
"""
import os
import json
import numpy as np
import reanalysis_eta_v2 as R

OUT = R.OUT


def first_zero(t, C, run):
    """Linear interpolation of the first sign change of C from + to -; returns (t0, eta(t0))."""
    k = np.argmax(C <= 0)
    if C[k] > 0:                      # never crosses within the window
        return float("nan"), float("nan")
    f = C[k - 1] / (C[k - 1] - C[k])
    t0 = t[k - 1] + f * (t[k] - t[k - 1])
    return float(t0), float(run[k - 1] + f * (run[k] - run[k - 1]))


def read_press(path):
    vals = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 6:
                try:
                    int(p[0])
                    vals.append(float(p[2]))
                except ValueError:
                    continue
    return float(np.mean(vals))


def main():
    res = json.load(open(os.path.join(OUT, "reanalysis_v2.json")))
    grp = {(g["comp"], g["T_nom"]): g for g in res["groups"]}
    rows, out = [], {}
    for comp, s in R.SYSTEMS.items():
        V = s["L"] ** 3
        for T_nom in sorted(s["replica_groups"]):
            Cs, runs, t0s, e0s, Ps = [], [], [], [], []
            for lbl in s["replica_groups"][T_nom]:
                f_sacf, f_log, _ = R.run_files(s["data_dir"], lbl)
                blk = R.read_sacf_last_block(f_sacf)
                t = blk[:, 1] * R.dt
                C = (blk[:, 3] + blk[:, 4] + blk[:, 5]) / 3.0
                tt, run, T = R.replica_eta_running(s["data_dir"], lbl, V)
                t0, e0 = first_zero(t, C, run)
                t0s.append(t0); e0s.append(e0); Ps.append(read_press(f_log) / 1000.0)
                Cs.append(C * V / (R.kB_bar * T)); runs.append(run)
            n = min(len(c) for c in Cs)
            Cm = np.mean([c[:n] for c in Cs], axis=0); rm = np.mean([r[:n] for r in runs], axis=0)
            t0m, e0m = first_zero(t[:n], Cm, rm)
            g = grp[(comp, T_nom)]
            r = dict(comp=comp, T_nom=T_nom, n=len(t0s),
                     t0_fs_mean_sacf=1000 * t0m, eta_t0_mean_sacf=e0m,
                     t0_fs_range=[1000 * np.nanmin(t0s), 1000 * np.nanmax(t0s)],
                     eta_t0_range=[float(np.nanmin(e0s)), float(np.nanmax(e0s))],
                     eta_tmax=g["eta_obs"], eta_fit=g["eta_inf"], flag=g["flag"],
                     ratio_tmax_over_t0=g["eta_obs"] / e0m, ratio_fit_over_t0=g["eta_inf"] / e0m,
                     P_kbar_mean=float(np.mean(Ps)), P_kbar_range=[float(min(Ps)), float(max(Ps))])
            out[f"{comp}/{T_nom}"] = r
            rows.append(r)
            print(f"{comp} {T_nom:5d} n={r['n']:2d} t0={r['t0_fs_mean_sacf']:5.1f} fs ({r['t0_fs_range'][0]:.0f}-{r['t0_fs_range'][1]:.0f}) "
                  f"eta(t0)={e0m:.3f} ({r['eta_t0_range'][0]:.3f}-{r['eta_t0_range'][1]:.3f})  eta(tmax)/eta(t0)={r['ratio_tmax_over_t0']:.1f} "
                  f"fit/eta(t0)={r['ratio_fit_over_t0']:.1f}  P={r['P_kbar_mean']:.1f} kbar ({r['P_kbar_range'][0]:.1f}-{r['P_kbar_range'][1]:.1f})")
    json.dump(out, open(os.path.join(OUT, "firstzero_pressure.json"), "w"), indent=1, default=float)
    lines = ["| Comp. | T_nom (K) | n | t₀ (fs) | η(t₀) (mPa·s) | η(t_max) / η(t₀) | η fit / η(t₀) | P (kbar) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['comp']} | {r['T_nom']} | {r['n']} | {r['t0_fs_mean_sacf']:.0f} ({r['t0_fs_range'][0]:.0f}–{r['t0_fs_range'][1]:.0f}) | "
                     f"{r['eta_t0_mean_sacf']:.2f} ({r['eta_t0_range'][0]:.2f}–{r['eta_t0_range'][1]:.2f}) | {r['ratio_tmax_over_t0']:.0f} | "
                     f"{r['ratio_fit_over_t0']:.0f} | {r['P_kbar_mean']:.1f} ({r['P_kbar_range'][0]:.1f}–{r['P_kbar_range'][1]:.1f}) |")
    note = ("\nt₀: first zero crossing of the replica-mean SACF (replica range in brackets); η(t₀): Green–Kubo integral up "
            "to t₀. η(t_max) and η fit are the group values of Table 2 (for lower-bound groups the fit is not the reported "
            "value). P: mean thermo pressure of the production run (total, including the kinetic part); replica range in "
            "brackets.\n")
    open(os.path.join(OUT, "firstzero_pressure.md"), "w").write("\n".join(lines) + "\n" + note)


if __name__ == "__main__":
    main()
