"""Exploratory (2026-12-30): windows past the merged 125 ps SACF, from shear_pressures.dat (every 100 steps = 2.5 fs)
of the twelve 1 ns runs, up to 300 ps (<= T_run/3). Same estimator as extension_1ns_partial_2026-12-29/partial_eta.py
(FFT ACF, not mean-subtracted, three shear components averaged; ZOM b = 1/2 fit at 10 fs; SE = max(replica SEM,
GK noise 2 sqrt(t_w/3T_run)/sqrt(n))); T_eff from the joined 1 ns log. Checked against the 0.25 fs SACF at 125 ps."""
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

s = R.SYSTEMS["1:1.3"]; V = s["L"] ** 3
WMAX, WINDOWS, T_RUN = 300.0, (125.0, 150.0, 200.0, 250.0, 300.0), 1000.0


def acf(x, L):
    n = len(x); f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:L + 1] / (n - np.arange(L + 1))


E, labs = [], []
for lab in s["replica_groups"][500]:
    r = lab.split("/")[1]
    P = np.loadtxt(os.path.join(DATA, r, "shear_pressures.dat"), comments="#")
    assert len(P) == 400001 and np.all(np.diff(P[:, 0]) == 100), r
    Teff = R.read_log_teff(os.path.join(DATA, r, "log.lammps"))
    dts = 100 * R.dt; L = int(round(WMAX / dts))
    C = np.mean([acf(P[:, k], L) for k in range(1, 4)], axis=0)
    t = np.arange(L + 1) * dts
    run = np.concatenate([[0.0], np.cumsum((C[1:] + C[:-1]) / 2 * dts)])
    E.append(V / (R.kB_bar * Teff) * run * 1e-7 * 1e3); labs.append(r)
E = np.array(E); n = len(E); m = E.mean(0)
R.SUB = int(round(0.01 / (t[1] - t[0])))
out = {}
for w in WINDOWS:
    k = int(np.searchsorted(t, w - 1e-9)); f = R.fit_models(t[:k + 1], m[:k + 1], 0.5)["zom"]
    rel = max(E[:, k].std(ddof=1) / np.sqrt(n) / m[k], R.gk_noise_rel(w, T_RUN) / np.sqrt(n))
    out[w] = dict(eta_tmax=float(m[k]), se=float(rel * m[k]), eta_fit=float(f["eta_inf"]), tau2=float(f["tau2"]),
                  ratio=float(w / f["tau2"]), flag=R.classify(w, f["tau2"]))
    print(f"{w:5.0f} ps: eta(tmax) {m[k]:5.1f} ± {rel * m[k]:4.1f}   fit {f['eta_inf']:5.1f}   tau2 {f['tau2']:6.1f}   "
          f"tmax/tau2 {w / f['tau2']:.2f}  {out[w]['flag']}")
json.dump(out, open(os.path.join(OUTD, "longer_windows_final.json"), "w"), indent=1)
np.savez_compressed(os.path.join(OUTD, "longer_windows_final_running.npz"), t=t, E=E, labels=np.array(labs))
