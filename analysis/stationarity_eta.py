"""
stationarity_eta.py  (2026-12-05)

Cold3 referee panel, major 1: the production runs are not stationary (configurational energy falls
through every run) and the LAMMPS SACFs were accumulated from t = 0, so the early transient is inside
every eta. This script recomputes the Green-Kubo running integral from the stored shear-stress series
(shear_pressures_gpu_T*.dat: pxy, pxz, pyz every 100 steps = 2.5 fs) using only time origins after a
discarded initial fraction f of each run, and compares eta(t_max) with the full-run value on the same
2.5 fs basis. The full-run 2.5 fs result is first checked against the LAMMPS 0.25 fs ave/correlate value.

Read-only on the data; writes only to stationarity_check/.
"""
import os
import json
import numpy as np
import reanalysis_eta_v2 as R

ROOT = os.path.dirname(os.path.abspath(__file__))
# n12 writes to stationarity_check/ (as before); other campaigns (ANALYSIS_CAMPAIGN=v3) to stationarity_check_<campaign>/
OUT = os.path.join(ROOT, "stationarity_check" if R.CAMPAIGN_NAME == "n12" else f"stationarity_check_{R.CAMPAIGN_NAME}")
TREE = R.CAMPAIGN.get("layout") == "tree"
DT_SAMPLE = 100 * R.dt          # ps between stored stress samples (2.5 fs)
FRACS = [0.0, 0.1, 0.25, 0.5]   # fraction of each run discarded before the first time origin
NBOOT = 4000
rng = np.random.default_rng(12345)


def load_stress(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 1:4]


def acf_unbiased(x, nlag):
    """Autocorrelation <x(t0) x(t0+k)> averaged over all origins, k = 0..nlag-1 (FFT, unbiased)."""
    n = len(x)
    m = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, m)
    c = np.fft.irfft(f * np.conj(f), m)[:nlag]
    return c / (n - np.arange(nlag))


def eta_tmax(P, frac, t_max, V, T):
    """eta(t_max) from origins in the part of the run after the discarded fraction."""
    start = int(round(frac * len(P)))
    seg = P[start:]
    nlag = int(round(t_max / DT_SAMPLE)) + 1
    C = np.mean([acf_unbiased(seg[:, k], nlag) for k in range(3)], axis=0)
    t = np.arange(nlag) * DT_SAMPLE
    run = np.concatenate([[0.0], np.cumsum((C[1:] + C[:-1]) / 2 * np.diff(t))])
    return V / (R.kB_bar * T) * run[-1] * 1e-7 * 1e3


def boot_ratio(a, b):
    """Ratio of means mean(b)/mean(a) for paired per-replica values, with a replica bootstrap CI."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    r0 = b.mean() / a.mean()
    if n < 3:
        return r0, float("nan"), float("nan")
    idx = rng.integers(0, n, size=(NBOOT, n))
    rs = b[idx].mean(1) / a[idx].mean(1)
    return r0, float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, res = [], {}
    pooled = {f: ([], []) for f in FRACS[1:]}
    check = []
    for comp, s in R.SYSTEMS.items():
        V = s["L"] ** 3
        for T_nom in R.TEMPS:
            labels = s["replica_groups"].get(T_nom, [str(T_nom)])
            t_max = None
            per = {f: [] for f in FRACS}
            for lbl in labels:
                p = (os.path.join(s["data_dir"], lbl, "shear_pressures.dat") if TREE
                     else os.path.join(s["data_dir"], f"shear_pressures_gpu_T{lbl}.dat"))
                if not os.path.exists(p):
                    continue
                t_l, e_l, T = R.replica_eta_running(s["data_dir"], lbl, V)   # LAMMPS 0.25 fs, full run
                t_max = t_l[-1]
                P = load_stress(p)
                for f in FRACS:
                    per[f].append(eta_tmax(P, f, t_max, V, T))
                check.append(per[0.0][-1] / e_l[-1])
            n = len(per[0.0])
            if n == 0:
                continue
            g = dict(comp=comp, T_nom=T_nom, n=n, t_max=t_max,
                     eta_full=float(np.mean(per[0.0])), eta_rep={str(f): [float(x) for x in per[f]] for f in FRACS})
            for f in FRACS[1:]:
                r, lo, hi = boot_ratio(per[0.0], per[f])
                g[f"ratio_drop{int(100 * f)}"] = [float(r), lo, hi]
                pooled[f][0].extend(per[0.0]); pooled[f][1].extend(per[f])
            res[f"{comp}/{T_nom}"] = g
            rows.append(g)
            print(f"{comp} {T_nom:5d} n={n:2d} eta(full,2.5fs)={g['eta_full']:8.3f}  "
                  + "  ".join(f"drop{int(100*f)}%: {g[f'ratio_drop{int(100*f)}'][0]:.2f} "
                              f"[{g[f'ratio_drop{int(100*f)}'][1]:.2f}-{g[f'ratio_drop{int(100*f)}'][2]:.2f}]"
                              for f in FRACS[1:]), flush=True)
    check = np.array(check)
    print(f"\n2.5 fs vs LAMMPS 0.25 fs eta(t_max), full run, per replica: median {np.median(check):.3f}, "
          f"range {check.min():.3f}-{check.max():.3f}")
    # pooled over all replicas of all multi-replica groups, as log-ratio per replica
    summ = {}
    for f in FRACS[1:]:
        a, b = np.array(pooled[f][0]), np.array(pooled[f][1])
        lr = np.log(np.clip(b, 1e-6, None) / np.clip(a, 1e-6, None))
        ok = (a > 0) & (b > 0)
        summ[f"drop{int(100 * f)}"] = dict(median_ratio=float(np.exp(np.median(lr[ok]))), n=int(ok.sum()))
    print("pooled per-replica median ratio:", summ)
    json.dump(dict(groups=res, check_2p5fs_vs_lammps=dict(median=float(np.median(check)), min=float(check.min()),
                                                          max=float(check.max())), pooled=summ),
              open(os.path.join(OUT, "stationarity_eta.json"), "w"), indent=1)
    lines = ["| Comp. | T_nom (K) | n | η(t_max), full run (mPa·s) | discard 10% | discard 25% | discard 50% |",
             "|---|---|---|---|---|---|---|"]
    for g in rows:
        cells = []
        for f in FRACS[1:]:
            r, lo, hi = g[f"ratio_drop{int(100 * f)}"]
            cells.append(f"{r:.2f}" + (f" [{lo:.2f}–{hi:.2f}]" if np.isfinite(lo) else ""))
        lines.append(f"| {g['comp']} | {g['T_nom']} | {g['n']} | {g['eta_full']:.3g} | " + " | ".join(cells) + " |")
    note = ("\nRatios: mean η(t_max) with time origins only after the discarded fraction of each run, over the "
            "full-run mean, both from the 2.5 fs stress series; 95% replica-bootstrap interval for n ≥ 3. "
            f"Full-run 2.5 fs η(t_max) / LAMMPS 0.25 fs value: median {np.median(check):.3f} "
            f"({check.min():.3f}–{check.max():.3f}).\n")
    open(os.path.join(OUT, "stationarity_eta.md"), "w").write("\n".join(lines) + "\n" + note)


if __name__ == "__main__":
    main()
