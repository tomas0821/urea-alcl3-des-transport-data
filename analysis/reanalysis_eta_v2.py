"""
reanalysis_eta_v2.py  (2026-12-01)

Re-analysis of the Green-Kubo viscosity and diffusion results after the cold2 referee panel
(referee_report_2026-12-01_cold2.md, majors 1-5). No new MD: same SACF/MSD files.

What changes relative to analyze_viscosity_corrected.py (v1):
  1. Decay model. v1's "double-exponential" A*a*(1-e^-t/a) + (1-A)*b*(1-e^-t/b) is not
     dimensionally consistent (its eta_inf depends on the time unit). v2 uses the form of
     Zhang, Otani & Maginn, JCTC 11, 3537 (2015), Eq. 2:
         eta(t) = A*alpha*tau1*(1-e^-t/tau1) + A*(1-alpha)*tau2*(1-e^-t/tau2)
     (A = overall amplitude [mPa s/ps], alpha = mixing weight), fitted to the replica-mean
     running integral with weights 1/t^b (ZOM Sec. 3.2.1). ZOM fit b to sigma(t) over ~100
     trajectories; with our 3-5 replicas the fitted b scatters from 0.15 to 1.06 and makes
     the 4-parameter fit unstable (tau2 runs to its bound at 900 K), so b is fixed at the
     long-time value 1/2 (sigma of a running GK integral grows as t^1/2; ZOM found 0.52).
     A unit-invariance test is run on every fit.
  2. Confidence. v1 flagged by R^2, which runs opposite to convergence. v2 classifies by how
     many slow decay times the window holds, t_max / tau_slow (tau_slow = ZOM tau2):
         plateau       t_max >= 3 tau_slow   (>= 95 % of the slow component observed)
         extrapolated  1 <= t_max/tau_slow < 3
         lower bound   t_max < tau_slow      (eta(t_max) is the defensible number)
     (The observed fraction eta(t_max)/eta_inf is reported too, but noise pushes it above 1
     at converged points, so it is not used to classify.)
  3. Uncertainty. Every eta and D carries a standard error:
         eta: max(empirical replica SEM, GK-noise SEM), with the GK noise per replica
              sigma/eta = 2*sqrt(t_w/(3*T_run)) (three averaged shear components;
              Jones & Mandadapu, JCP 136, 154102 (2012)); relative SEM of eta(t_max) is
              carried over to eta_inf. Model systematic = half-range of {ZOM, single-exp} x
              {b = 0, 1/2} (fits pinned at the tau bound excluded), reported apart.
              (2026-12-21, cold-round F008; campaign key eta_se_bootstrap, on for v3) Where the fitted
              eta_inf is the reported value (plateau and
              extrapolated points), the relative SE is the largest of the two above and the SD of
              ln(eta_inf) over a replica bootstrap of the fit (resample the n replicas with replacement,
              average the running integrals, refit; 1000 resamples for n >= 8, 300 for n < 8; fixed
              seeds; cached in <out_dir>/bootstrap_eta_cache.json keyed by a hash of the input).
              (2026-12-22, cross-model F019; campaign key eta_se_anneal, on for v3) Where every anneal (run.json
              start_state) seeds at least two runs of a group (the 12-run 300 and 500 K points), the SE of
              eta(t_max) also takes the anneal as the unit (SD of the anneal means / sqrt(number of anneals));
              the largest estimate is used. The same anneal SE of D is stored as a diagnostic (D_se_anneal).
              (2026-12-22, cross-model F022; fit_start_scan_ps) the ZOM b = 1/2 fit is repeated from later fit
              starts and stored (fit_start_scan); the reported values are unchanged.
         D:   replica SEM of per-replica D; for n = 1 the median per-replica relative SD of the
              n >= 3 groups at T >= 900 K. Per-replica D (campaign key D_method):
              single_origin (default; n12): msd.dat from LAMMPS (one time origin), last 50 % of the run.
              multi_origin (v3, 2026-12-21, cold-round F003/F004): all-atom MSD from the stored frames
              (dump.lammpstrj, every 2.5 ps), averaged over all time origins, system centre-of-mass drift
              removed, unwrapped by the minimum image between frames; D = slope/6 over lags
              D_window_frac = [1/4, 1/2] of the run (alternative window [1/10, 1/2] stored as D_alt).
              The single-origin D is kept in the JSON (D_single, D_single_rep). (2026-12-22, cross-model F020)
              The same MSD and window per species (Al, Cl, urea C) is stored as D_species.
  4. MSD regime, from the single-origin MSD (msd.dat) reached at the end of the run (median over replicas):
         diffusive   MSD_end >= 36 A^2  (RMS displacement >= 6 A, beyond one molecular diameter)
         onset       16 <= MSD_end < 36 A^2 (RMS 4-6 A, about one molecular diameter)
         caged       MSD_end < 16 A^2   (RMS < 4 A: D is an apparent value, not a long-time D)
  5. Arrhenius (D, T >= 900 K): weighted least squares with SE; composition gap with z, p.
  6. Thermostat control (1:1.3, 700 K, Tdamp 0.1 vs 2.0 ps, n = 3 each): like-for-like.

Which runs are analyzed (2026-12-10): run_discovery.py finds them on disk for the campaign named by
ANALYSIS_CAMPAIGN (default: runs_config.json's default_campaign, "n12"); exclusions, box edges and
per-campaign settings are in runs_config.json. No replica list is edited by hand. See README_analysis.md.

Writes only to the campaign's out_dir (reanalysis_v2/ for n12). Safe to import (all work under main()).
"""
import os
import json
import numpy as np
from scipy.optimize import curve_fit
from scipy import stats

import run_discovery

ROOT = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_NAME = run_discovery.campaign_name()
CAMPAIGN = run_discovery.campaign(CAMPAIGN_NAME)
# REANALYSIS_OUT overrides the output folder (e.g. an interim run); the n = 4 outputs of 2026-12-01..04
# are frozen in reanalysis_v2_n4_2026-12-04/.
OUT = os.environ.get("REANALYSIS_OUT", os.path.join(ROOT, CAMPAIGN["out_dir"]))
kB_bar = 138.065          # kB in units giving eta in mPa s with the v1 prefactor below
dt = 0.000025             # ps per MD step (0.025 fs)
k_B_eV = 8.617333e-5
B_FIXED = 0.5
SUB = 40                  # running-integral subsampling for the fits (10 fs spacing)
# production length per replica (ps): from runs_config.json (flat layout) or each run's run.json (tree layout)
T_RUN = CAMPAIGN.get("t_run_ps")
ARR_TMIN = CAMPAIGN.get("arrhenius_Tmin")          # lowest T_nom in the Arrhenius fit of D (None: no fit)
D_SE_REF_TMIN = CAMPAIGN.get("D_se_ref_Tmin", 900)  # n = 1 groups: D SE from the n >= 3 groups at T >= this
D_METHOD = CAMPAIGN.get("D_method", "single_origin")   # "single_origin" (msd.dat) or "multi_origin" (dump frames)
D_WIN = tuple(CAMPAIGN.get("D_window_frac", [0.25, 0.5]))   # multi-origin fit window, fractions of the run
D_WIN_ALT = (0.1, 0.5)                                 # sensitivity window, stored as D_alt
# LAMMPS type order of the production data files: 1 Al, 2 Cl, 3 C, 4 H, 5 N, 6 O (masses for the COM drift)
MASS_BY_TYPE = {1: 26.982, 2: 35.453, 3: 12.011, 4: 1.008, 5: 14.007, 6: 15.999}
ETA_BOOT = CAMPAIGN.get("eta_se_bootstrap", False)      # replica bootstrap of the fit in the eta SE (v3)
BOOT_SEED = 20261220
# (2026-12-22, cross-model F019) anneal as the unit of the eta(t_max) SE where each anneal seeds >= 2 runs of a group
ETA_SE_ANNEAL = CAMPAIGN.get("eta_se_anneal", False)
# (2026-12-22, cross-model F022) later fit starts (ps) for the fit-start sensitivity table; reported values unchanged
FIT_START_SCAN = tuple(CAMPAIGN.get("fit_start_scan_ps", []))
B1_FIT_START = float(CAMPAIGN.get("b1_fit_start_ps", 0.0))   # start of the b = 1 alternative fit (ps); 0 = as the main fit
# (2026-12-22, cross-model F020) species for the multi-origin species D; C is the urea carbon (one per urea molecule)
SPECIES = {"Al": 1, "Cl": 2, "C": 3}
BOOT_FIT_VERSION = "fit_models 2026-12-10, b = 1/2, SUB = 40"   # part of the cache key: change it if fit_models changes

# SYSTEMS[comp] = dict(data_dir, L, replica_groups={T: [labels]}, runs={T: [run dicts]}), found on disk.
# n12: 1:1.3 300 K uses the 8 long-window runs (250 ps, 62.5 ps window; 2026-12-02..05), which replace the
# 4 original 125 ps / 25 ps-window runs (excluded in runs_config.json, with the reason).
SYSTEMS, SKIPPED, EXCLUDED = run_discovery.discover(CAMPAIGN_NAME)
TEMPS = sorted({T for s in SYSTEMS.values() for T in s["replica_groups"]})
_TC = CAMPAIGN.get("thermostat_control")
THERMO_DIR = os.path.join(ROOT, _TC["weak_dir"]) if _TC else None


def run_files(data_dir, lbl):
    """(SACF, log, MSD) paths of one run: tree layout <data_dir>/<lbl>/..., else the flat names."""
    d = os.path.join(data_dir, lbl)
    if os.path.isdir(d):
        return os.path.join(d, "shear_corr.dat"), os.path.join(d, "log.lammps"), os.path.join(d, "msd.dat")
    return (os.path.join(data_dir, f"shear_corr_gpu_T{lbl}.dat"), os.path.join(data_dir, f"log_prod_gpu_T{lbl}.lammps"),
            os.path.join(data_dir, f"msd_gpu_T{lbl}.dat"))


def t_run_for(comp, T_nom):
    """Production length (ps) per replica of a group."""
    if T_RUN is not None:
        return T_RUN.get(f"{comp}/{T_nom}", T_RUN["default"])
    vals = {r["t_run"] for r in SYSTEMS[comp]["runs"][T_nom]}
    if None in vals or len(vals) != 1:
        raise SystemExit(f"{comp} {T_nom} K: production lengths {sorted(vals, key=str)} (run.json prod_ps) are missing "
                         f"or differ; exclude the odd runs or set t_run_ps in runs_config.json")
    return vals.pop()


# ----------------------------------------------------------------------------- readers
def read_sacf_last_block(path):
    blocks, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) == 2:
                if cur:
                    blocks.append(np.array(cur, dtype=float))
                cur = []
            elif len(p) == 6:
                cur.append(p)
    if cur:
        blocks.append(np.array(cur, dtype=float))
    return blocks[-1]


def read_log_teff(path):
    vals = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 6:
                try:
                    int(p[0])
                    vals.append(float(p[1]))
                except ValueError:
                    continue
    return float(np.mean(vals))


def read_msd(path):
    s, m = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) == 2:
                s.append(float(p[0])); m.append(float(p[1]))
    return np.array(s), np.array(m)


def read_dump(path):
    """Frames of a LAMMPS dump with columns id type x y z (wrapped). Returns steps (nf), box edges (nf x 3),
    types (N, sorted by id) and coordinates (nf x N x 3, sorted by id)."""
    steps, edges, frames, types = [], [], [], None
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            steps.append(int(f.readline()))
            f.readline()
            n = int(f.readline())
            f.readline()
            b = np.array([f.readline().split()[:2] for _ in range(3)], dtype=float)
            edges.append(b[:, 1] - b[:, 0])
            head = f.readline().split()[2:]
            if head[:5] != ["id", "type", "x", "y", "z"]:
                raise SystemExit(f"{path}: dump columns {head}, expected id type x y z")
            a = np.array([f.readline().split()[:5] for _ in range(n)], dtype=float)
            a = a[np.argsort(a[:, 0])]
            if types is None:
                types = a[:, 1].astype(int)
            frames.append(a[:, 2:5])
    return np.array(steps), np.array(edges), types, np.array(frames)


def replica_D_multi(data_dir, lbl):
    """Multi-origin all-atom D of one run from its stored frames (see the module docstring)."""
    path = os.path.join(data_dir, lbl, "dump.lammpstrj")
    steps, L, types, X = read_dump(path)
    if not np.allclose(L, L[0], rtol=1e-6):
        raise SystemExit(f"{path}: the box changes between frames (NVT expected)")
    L = L[0]
    dX = np.diff(X, axis=0)
    dX -= L * np.round(dX / L)
    jump = np.abs(dX).max()
    if jump > 0.45 * L.min():
        raise SystemExit(f"{path}: an atom moved {jump:.1f} A between frames; minimum-image unwrapping is unsafe")
    U = np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])
    m = np.array([MASS_BY_TYPE[t] for t in types])
    com = (U * m[None, :, None]).sum(1) / m.sum()
    U -= (com - com[0])[:, None, :]
    t = (steps - steps[0]) * dt
    T_run = t[-1]
    # check against LAMMPS's single-origin msd.dat at the last stored frame
    s_l, m_l = read_msd(run_files(data_dir, lbl)[2])
    so_end = float(((U[-1] - U[0]) ** 2).sum(-1).mean())
    ratio = so_end / float(np.interp(steps[-1], s_l, m_l))
    if abs(ratio - 1) > 0.02:
        raise SystemExit(f"{path}: single-origin MSD from the frames / msd.dat = {ratio:.3f} at the last frame")
    nlag = (len(t) - 1) // 2
    lag = t[:nlag + 1]
    mo = np.zeros(nlag + 1)
    sp_mask = {sp: types == ty for sp, ty in SPECIES.items()}
    mo_sp = {sp: np.zeros(nlag + 1) for sp in SPECIES}
    for k in range(1, nlag + 1):
        d2 = ((U[k:] - U[:-k]) ** 2).sum(-1)
        mo[k] = d2.mean()
        for sp, sm in sp_mask.items():
            mo_sp[sp][k] = d2[:, sm].mean()

    def fit(frac, y=mo):
        w = (lag >= frac[0] * T_run - 1e-9) & (lag <= frac[1] * T_run + 1e-9)
        c = np.polyfit(lag[w], y[w], 1)
        fv = np.polyval(c, lag[w])
        r2 = 1 - np.sum((y[w] - fv) ** 2) / np.sum((y[w] - y[w].mean()) ** 2)
        ll = np.polyfit(np.log(lag[w]), np.log(y[w]), 1)[0]
        return c[0] / 6.0, float(r2), float(ll), int(w.sum())
    D, r2, ll, npts = fit(D_WIN)
    D_alt = fit(D_WIN_ALT)[0]
    D_sp = {sp: float(fit(D_WIN, mo_sp[sp])[0]) for sp in SPECIES}
    sp_end = {sp: float(mo_sp[sp][-1]) for sp in SPECIES}
    single = replica_D(data_dir, lbl)          # msd_end / msd_rise (regime) and the single-origin D
    return dict(D=float(D), R2=r2, loglog_slope=ll, n_fit_points=npts, D_alt=float(D_alt),
                msd_end=single["msd_end"], msd_rise=single["msd_rise"], D_single=single["D"],
                msd_mo_end=float(mo[-1]), frames_vs_msd_dat=float(ratio), max_frame_jump=float(jump),
                D_species=D_sp, msd_mo_end_species=sp_end)


def replica_eta_running(data_dir, lbl, V):
    f_sacf, f_log, _ = run_files(data_dir, lbl)
    blk = read_sacf_last_block(f_sacf)
    t = blk[:, 1] * dt
    C = (blk[:, 3] + blk[:, 4] + blk[:, 5]) / 3.0
    T = read_log_teff(f_log)
    run = np.concatenate([[0.0], np.cumsum((C[1:] + C[:-1]) / 2 * np.diff(t))])
    return t, V / (kB_bar * T) * run * 1e-7 * 1e3, T


def replica_D(data_dir, lbl):
    steps, msd = read_msd(run_files(data_dir, lbl)[2])
    mask = steps >= steps[-1] * 0.5
    t, m = steps[mask] * dt, msd[mask]
    c = np.polyfit(t, m, 1)
    fv = np.polyval(c, t)
    r2 = 1 - np.sum((m - fv) ** 2) / np.sum((m - m.mean()) ** 2)
    # local log-log slope over the fit window, and the MSD rise across it
    pos = (t > 0) & (m > 0)
    slope_ll = np.polyfit(np.log(t[pos]), np.log(m[pos]), 1)[0]
    return dict(D=c[0] / 6.0, R2=r2, msd_end=float(m[-1]), msd_rise=float(m[-1] - m[0]),
                loglog_slope=float(slope_ll))


# ----------------------------------------------------------------------------- models
def single_exp(t, eta_inf, tau):
    return eta_inf * (1 - np.exp(-t / tau))


def zom_double(t, A, alpha, tau1, tau2):
    return A * alpha * tau1 * (1 - np.exp(-t / tau1)) + A * (1 - alpha) * tau2 * (1 - np.exp(-t / tau2))


def fit_models(t, eta, b, t_unit=1.0):
    """Weighted fits (sigma = t^b) of the running integral; t in ps, rescaled by t_unit to test
    unit invariance. Returns eta_inf for both models plus parameters (in ps)."""
    t_max = t[-1]
    sel = slice(SUB, None, SUB)            # skip t = 0 (zero weight denominator)
    tf, ef = t[sel] / t_unit, eta[sel]
    sig = tf ** b
    tmx = t_max / t_unit
    out = {}
    # single exponential
    best = None
    for tau0 in [0.1, 1.0, 5.0, 20.0]:
        try:
            p, _ = curve_fit(single_exp, tf, ef, p0=[max(ef[-1], 1e-3), tau0 / t_unit], sigma=sig,
                             bounds=([0, 1e-4 / t_unit], [ef.max() * 20 + 1, 5 * tmx]), maxfev=40000)
            chi = np.sum(((ef - single_exp(tf, *p)) / sig) ** 2)
            if best is None or chi < best[0]:
                best = (chi, p)
        except Exception:
            continue
    chi_s, (ei, tau) = best
    out["single"] = dict(eta_inf=ei, tau=tau * t_unit, chi2=chi_s)
    # ZOM double exponential
    A0 = max((ef[1] - ef[0]) / (tf[1] - tf[0]), 1e-3)   # initial slope ~ A
    best = None
    for a0 in [0.3, 0.7, 0.95]:
        for t1 in [0.01, 0.1, 0.5]:
            for t2 in [1.0, 5.0, 20.0, 60.0]:
                if t2 <= t1:
                    continue
                try:
                    p, _ = curve_fit(zom_double, tf, ef, p0=[A0 * 3, a0, t1 / t_unit, t2 / t_unit], sigma=sig,
                                     bounds=([0, 0, 1e-4 / t_unit, 1e-4 / t_unit],
                                             [np.inf, 1, 5 * tmx, 5 * tmx]), maxfev=60000)
                    chi = np.sum(((ef - zom_double(tf, *p)) / sig) ** 2)
                    if best is None or chi < best[0]:
                        best = (chi, p)
                except Exception:
                    continue
    chi_d, (A, al, t1, t2) = best
    if t1 > t2:                                   # order the components
        t1, t2, al = t2, t1, 1 - al
    eta_d = A * al * t1 + A * (1 - al) * t2
    out["zom"] = dict(eta_inf=eta_d, A=A / t_unit, alpha=al, tau1=t1 * t_unit, tau2=t2 * t_unit,
                      tau_slow=(t2 if (1 - al) * t2 > 0.05 * al * t1 else t1) * t_unit, chi2=chi_d)
    return out


def power_law_b(t, sd):
    m = (t >= 1.0) & (sd > 0)
    return float(np.polyfit(np.log(t[m]), np.log(sd[m]), 1)[0])


def gk_noise_rel(t_w, T_run):
    return 2.0 * np.sqrt(t_w / (3.0 * T_run))


def classify(t_max, tau_slow):
    r = t_max / tau_slow
    if r >= 3:
        return "plateau"
    if r >= 1:
        return "extrapolated"
    return "lower bound"


def msd_regime(msd_end):
    if msd_end >= 36:
        return "diffusive"
    if msd_end >= 16:
        return "onset"
    return "caged"


# ----------------------------------------------------------------------------- replica bootstrap of the fit
_BOOT = {}


def _boot_one(idx):
    t, E = _BOOT["t"], _BOOT["E"]
    em = E[list(idx)].mean(axis=0)
    try:
        f = fit_models(t, em, B_FIXED)["zom"]
        return float(f["eta_inf"]), float(f["tau2"])
    except Exception:
        return float("nan"), float("nan")


def eta_bootstrap(comp, T_nom, t, E):
    """ln(eta_inf) over replica resamples of the ZOM b = 1/2 fit, cached by a hash of the input."""
    import hashlib
    from multiprocessing import Pool
    n = len(E)
    nboot = 1000 if n >= 8 else 300
    seed = [BOOT_SEED, int(T_nom), int(round(float(comp.split(":")[1]) * 10))]
    h = hashlib.sha256()
    for x in (t, E):
        h.update(np.ascontiguousarray(x, dtype=float).tobytes())
    h.update(f"{BOOT_FIT_VERSION}|{nboot}|{seed}".encode())
    key = f"{comp}/{T_nom}"
    cache_path = os.path.join(OUT, "bootstrap_eta_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    if key in cache and cache[key]["hash"] == h.hexdigest():
        res = cache[key]
    else:
        rng = np.random.default_rng(seed)
        idx = [tuple(rng.integers(0, n, n)) for _ in range(nboot)]
        _BOOT.update(t=t, E=E)
        with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
            out = p.map(_boot_one, idx, chunksize=4)
        res = dict(hash=h.hexdigest(), nboot=nboot, seed=seed,
                   eta_inf=[o[0] for o in out], tau2=[o[1] for o in out])
        cache[key] = res
        json.dump(cache, open(cache_path, "w"))
    e = np.array(res["eta_inf"], dtype=float)
    tau2 = np.array(res["tau2"], dtype=float)
    ok = np.isfinite(e) & (e > 0)
    le = np.log(e[ok])
    return dict(nboot=res["nboot"], n_failed=int((~ok).sum()), rel_se=float(le.std(ddof=1)),
                p16=float(np.exp(np.percentile(le, 16))), p84=float(np.exp(np.percentile(le, 84))),
                frac_tau2_pinned=float(np.mean(tau2[ok] >= 4.9 * t[-1])))


# ----------------------------------------------------------------------------- analysis
def analyze_group(comp, T_nom, data_dir, labels, V):
    reps = [replica_eta_running(data_dir, l, V) for l in labels]
    t = reps[0][0]
    for l, r in zip(labels, reps):        # replicas are pooled lag by lag: their SACF windows must match
        if not np.array_equal(r[0], t):
            raise SystemExit(f"{comp} {T_nom} K: SACF window of {l} differs from {labels[0]}; exclude one in runs_config.json")
    # the window is read from the SACF lag column; where run.json states it (corr_window_ps), the two must agree
    for r in SYSTEMS.get(comp, {}).get("runs", {}).get(T_nom, []):
        w = r.get("corr_window_ps")
        if w is not None and abs(t[-1] - float(w)) > 0.01 * float(w):
            raise SystemExit(f"{comp} {T_nom} K {r['label']}: SACF window {t[-1]:.3f} ps in shear_corr.dat, "
                             f"corr_window_ps {w} in run.json")
    E = np.array([r[1] for r in reps])
    Teff = np.array([r[2] for r in reps])
    n = len(labels)
    t_max = t[-1]
    eta_mean = E.mean(axis=0)
    b_fit = power_law_b(t, E.std(axis=0, ddof=1)) if n >= 3 else float("nan")
    b = B_FIXED
    fits = fit_models(t, eta_mean, b)
    # model systematic: ZOM and single exponential, b = 0 and 1/2, excluding pinned fits. Where n >= 8
    # (300 and 500 K) b is measurable (fitted 0.84-0.99), so the ZOM fit at b = 1 is added to the range
    # (the single exponential at b = 1 is not: it misses the slow component and falls far below eta(t_max)).
    alt = [(fits, True), (fit_models(t, eta_mean, 0.0), True)]
    _k1 = int(round(B1_FIT_START / (t[1] - t[0]))) if B1_FIT_START > 0 else 0
    fit_b1 = fit_models(t[_k1:], eta_mean[_k1:], 1.0) if n >= 8 else None
    if fit_b1 is not None:
        alt.append((fit_b1, False))
    cands = []
    for fz, with_single in alt:
        if fz["zom"]["tau2"] < 4.9 * t_max:
            cands.append(fz["zom"]["eta_inf"])
        if with_single and fz["single"]["tau"] < 4.9 * t_max:
            cands.append(fz["single"]["eta_inf"])
    model_sys = 0.5 * (max(cands) - min(cands))
    # unit-invariance test of the ZOM form (time in fs and in 10 ps units)
    inv = [fit_models(t, eta_mean, b, t_unit=u)["zom"]["eta_inf"] for u in (0.001, 10.0)]
    eta_obs = float(eta_mean[-1])
    eta_inf = float(fits["zom"]["eta_inf"])
    eta_s = float(fits["single"]["eta_inf"])
    f_obs = eta_obs / eta_inf if eta_inf > 0 else float("nan")
    # truncated-window sensitivity (t_cut = 0.6 t_max)
    k = int(len(t) * 0.6)
    eta_cut = fit_models(t[:k], eta_mean[:k], b)["zom"]["eta_inf"]
    # uncertainties
    T_run = t_run_for(comp, T_nom)
    rel_theory = gk_noise_rel(t_max, T_run) / np.sqrt(n)
    if n >= 2:
        rel_emp = float(E[:, -1].std(ddof=1) / np.sqrt(n) / eta_obs)
    else:
        rel_emp = float("nan")
    # anneal as the unit (ETA_SE_ANNEAL): only where every anneal seeds >= 2 runs of the group
    rel_anneal, anneal_ids = float("nan"), None
    if ETA_SE_ANNEAL:
        st_map = {r["label"]: r.get("start_state") for r in SYSTEMS[comp].get("runs", {}).get(T_nom, [])}
        if all(st_map.get(l) for l in labels):
            anneal_ids = [os.path.basename(os.path.dirname(st_map[l])) for l in labels]
            ua = sorted(set(anneal_ids))
            if len(ua) >= 2 and min(anneal_ids.count(a) for a in ua) >= 2:
                am = np.array([E[[i for i, a in enumerate(anneal_ids) if a == u], -1].mean() for u in ua])
                rel_anneal = float(am.std(ddof=1) / np.sqrt(len(ua)) / eta_obs)
    rel_data = float(np.nanmax([rel_theory, rel_emp, rel_anneal]))
    flag = classify(t_max, fits["zom"]["tau2"])
    boot = eta_bootstrap(comp, T_nom, t, E) if ETA_BOOT and flag != "lower bound" else None
    rel = max(rel_data, boot["rel_se"]) if boot is not None else rel_data
    _cand = {"Green-Kubo noise": rel_theory, "replica SEM": rel_emp, "anneal SE": rel_anneal}   # ties: first listed
    se_src = ("bootstrap" if boot is not None and boot["rel_se"] > rel_data
              else max((k for k in _cand if np.isfinite(_cand[k])), key=lambda k: _cand[k]))
    # fit-start sensitivity (FIT_START_SCAN): ZOM b = 1/2 refit from later starts; classified as the reported fit
    fs_scan = []
    for t0 in FIT_START_SCAN:
        k0 = int(round(t0 / (t[1] - t[0])))
        fz = fit_models(t[k0:], eta_mean[k0:], b)["zom"]
        fs_scan.append(dict(t0_ps=float(t0), eta_inf=float(fz["eta_inf"]), tau2=float(fz["tau2"]),
                            tau_slow=float(fz["tau_slow"]), t_over_tau=float(t_max / fz["tau2"]),
                            flag=classify(t_max, fz["tau2"]), pinned=bool(fz["tau2"] >= 4.9 * t_max)))
    # per-replica ZOM fits (for the replica-mean estimator and Table 3)
    per_rep = []
    for i in range(n):
        try:
            per_rep.append(fit_models(t, E[i], b)["zom"]["eta_inf"])
        except Exception:
            per_rep.append(float("nan"))
    # D
    Dinfo = [replica_D_multi(data_dir, l) if D_METHOD == "multi_origin" else replica_D(data_dir, l) for l in labels]
    Ds = np.array([d["D"] for d in Dinfo])
    Dextra = {}
    if D_METHOD == "multi_origin":
        Dsingle = np.array([d["D_single"] for d in Dinfo])
        Dalt = np.array([d["D_alt"] for d in Dinfo])
        Dextra = dict(D_single=float(Dsingle.mean()), D_single_rep=[float(x) for x in Dsingle],
                      D_single_se=float(Dsingle.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan"),
                      D_alt=float(Dalt.mean()), D_alt_rep=[float(x) for x in Dalt],
                      D_alt_se=float(Dalt.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan"),
                      D_window_frac=list(D_WIN), D_alt_window_frac=list(D_WIN_ALT),
                      frames_vs_msd_dat=[d["frames_vs_msd_dat"] for d in Dinfo],
                      max_frame_jump=max(d["max_frame_jump"] for d in Dinfo),
                      msd_mo_end=[d["msd_mo_end"] for d in Dinfo])
        Dextra["D_species"] = {}
        for sp in SPECIES:
            v = np.array([d["D_species"][sp] for d in Dinfo])
            Dextra["D_species"][sp] = dict(D=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan"),
                                           rep=[float(x) for x in v],
                                           msd_end=[d["msd_mo_end_species"][sp] for d in Dinfo])
    if anneal_ids is not None and np.isfinite(rel_anneal):     # diagnostic only: D keeps the replica SEM
        ua = sorted(set(anneal_ids))
        amD = np.array([Ds[[i for i, a in enumerate(anneal_ids) if a == u]].mean() for u in ua])
        Dextra["D_se_anneal"] = float(amD.std(ddof=1) / np.sqrt(len(ua)))
    return dict(
        comp=comp, T_nom=T_nom, n=n, T_eff=float(Teff.mean()), t_max=float(t_max), T_run=T_run,
        b=b, b_fitted=b_fit, eta_candidates=[float(c) for c in cands],
        eta_obs=eta_obs, eta_inf=eta_inf, eta_single=eta_s, eta_tcut06=float(eta_cut),
        unit_check=[float(x) for x in inv],
        zom=fits["zom"], single=fits["single"], f_obs=f_obs, t_over_tau=float(t_max / fits["zom"]["tau2"]),
        flag=flag,
        rel_se_theory=float(rel_theory), rel_se_emp=rel_emp, rel_se_data=rel_data, rel_se=float(rel),
        **({"rel_se_anneal": rel_anneal, "anneal_ids": anneal_ids} if ETA_SE_ANNEAL else {}),
        **({"fit_start_scan": fs_scan} if FIT_START_SCAN else {}),
        rel_se_boot=boot["rel_se"] if boot else None, eta_boot=boot, eta_se_src=se_src,
        eta_se=float(rel * eta_inf), eta_obs_se=float(rel_data * eta_obs),
        eta_model_sys=float(model_sys),
        eta_zom_b1=float(fit_b1["zom"]["eta_inf"]) if fit_b1 is not None else None,
        tau2_b1=float(fit_b1["zom"]["tau2"]) if fit_b1 is not None else None,
        tau1_b1=float(fit_b1["zom"]["tau1"]) if fit_b1 is not None else None,
        b1_fit_start_ps=B1_FIT_START if fit_b1 is not None else None,
        eta_rep_obs=[float(x) for x in E[:, -1]], eta_rep_inf=[float(x) for x in per_rep],
        D=float(Ds.mean()), D_rep=[float(x) for x in Ds],
        D_se=float(Ds.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan"),
        D_R2=[float(d["R2"]) for d in Dinfo],
        msd_end=[d["msd_end"] for d in Dinfo], msd_rise=[d["msd_rise"] for d in Dinfo],
        loglog=[d["loglog_slope"] for d in Dinfo],
        D_method=D_METHOD, **Dextra,
    )


def wls_arrhenius(T, D, D_se):
    x = 1.0 / np.asarray(T)
    y = np.log(D)
    s = np.asarray(D_se) / np.asarray(D)
    w = 1.0 / s ** 2
    X = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    cov = np.linalg.inv(X.T @ W @ X)
    beta = cov @ X.T @ W @ y
    resid = y - X @ beta
    dof = len(x) - 2
    chi2_red = float(resid @ W @ resid / dof) if dof > 0 else float("nan")
    scale = max(chi2_red, 1.0)          # inflate if the scatter exceeds the error bars
    se_slope = float(np.sqrt(cov[1, 1] * scale))
    # unweighted OLS for comparison
    sl, ic, r, p, se_ols = stats.linregress(x, y)
    return dict(Ea_meV=-beta[1] * k_B_eV * 1e3, Ea_se_meV=se_slope * k_B_eV * 1e3,
                chi2_red=chi2_red, Ea_ols_meV=-sl * k_B_eV * 1e3, Ea_ols_se_meV=se_ols * k_B_eV * 1e3)


def weak_thermo_labels():
    """Labels of the weak-thermostat control runs (THERMO_DIR, series from runs_config.json), replica order."""
    runs, _ = run_discovery._discover_flat(THERMO_DIR, _TC["comp"])
    runs = [r for r in runs if r["T"] == _TC["T"] and r["series"] == _TC["weak_series"]]
    return [r["label"] for r in sorted(runs, key=lambda r: r["rep"])]


def thermostat_control():
    comp = _TC["comp"]
    V = SYSTEMS[comp]["L"] ** 3
    tight_dir = SYSTEMS[comp]["data_dir"]
    res = {}
    for name, d, labs in [("tight (Tdamp 0.1 ps)", tight_dir, SYSTEMS[comp]["replica_groups"][_TC["T"]]),
                          ("weak (Tdamp 2.0 ps)", THERMO_DIR, weak_thermo_labels())]:
        reps = [replica_eta_running(d, l, V) for l in labs]
        t = reps[0][0]
        E = np.array([r[1] for r in reps])
        b = B_FIXED
        pooled = fit_models(t, E.mean(axis=0), b)
        per_zom = [fit_models(t, E[i], b)["zom"]["eta_inf"] for i in range(len(labs))]
        per_s = [fit_models(t, E[i], b)["single"]["eta_inf"] for i in range(len(labs))]
        res[name] = dict(T_eff=[float(r[2]) for r in reps], b=b,
                         pooled_zom=float(pooled["zom"]["eta_inf"]),
                         pooled_single=float(pooled["single"]["eta_inf"]),
                         eta_obs_rep=[float(x) for x in E[:, -1]],
                         zom_rep=[float(x) for x in per_zom], single_rep=[float(x) for x in per_s])
    a, w = res["tight (Tdamp 0.1 ps)"], res["weak (Tdamp 2.0 ps)"]
    tests = {}
    for key in ["eta_obs_rep", "zom_rep", "single_rep"]:
        x, y = np.array(a[key]), np.array(w[key])
        tt = stats.ttest_ind(x, y, equal_var=False)
        tl = stats.ttest_ind(np.log(x), np.log(y), equal_var=False)
        tests[key] = dict(tight_mean=float(x.mean()), tight_se=float(x.std(ddof=1) / np.sqrt(len(x))),
                          weak_mean=float(y.mean()), weak_se=float(y.std(ddof=1) / np.sqrt(len(y))),
                          rel_diff=float(y.mean() / x.mean() - 1), welch_p=float(tt.pvalue),
                          welch_p_log=float(tl.pvalue))
    res["tests"] = tests
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"campaign {CAMPAIGN_NAME}: " + "; ".join(
        f"{c} " + ", ".join(f"{T} K n={len(l)}" for T, l in s["replica_groups"].items()) for c, s in SYSTEMS.items()))
    for comp, lab, why in SKIPPED:
        print(f"  skipped {comp} {lab}: {why}")
    if not any(s["replica_groups"] for s in SYSTEMS.values()):
        raise SystemExit("no complete runs found")
    groups = []
    for comp, s in SYSTEMS.items():
        V = s["L"] ** 3
        for T_nom in TEMPS:
            if T_nom not in s["replica_groups"]:
                continue
            labels = s["replica_groups"][T_nom]
            g = analyze_group(comp, T_nom, s["data_dir"], labels, V)
            groups.append(g)
            print(f"{comp} {T_nom:5d} n={g['n']} b={g['b']:.2f} eta_obs={g['eta_obs']:8.3f} "
                  f"ZOM={g['eta_inf']:8.3f} [units {g['unit_check'][0]:.3f}/{g['unit_check'][1]:.3f}] "
                  f"single={g['eta_single']:8.3f} tcut0.6={g['eta_tcut06']:8.3f} f={g['f_obs']:.2f} "
                  f"t/tau={g['t_over_tau']:.1f} {g['flag']:12s} sys=±{g['eta_model_sys']:.2f} se={100*g['rel_se']:.0f}% (th {100*g['rel_se_theory']:.0f}, "
                  f"emp {100*g['rel_se_emp']:.0f}, ann {100*g.get('rel_se_anneal', float('nan')):.0f}, boot {100*(g['rel_se_boot'] or 0):.0f}) tau1={g['zom']['tau1']:.3f} tau2={g['zom']['tau2']:.2f} "
                  f"alpha={g['zom']['alpha']:.3f}", flush=True)

    # D for n = 1 groups: median per-replica relative SD of n >= 3 groups at T >= D_SE_REF_TMIN (900 K)
    rel_sd = [np.std(g["D_rep"], ddof=1) / np.mean(g["D_rep"]) for g in groups
              if g["n"] >= 3 and g["T_nom"] >= D_SE_REF_TMIN]
    rel_sd_hiT = float(np.median(rel_sd)) if rel_sd else float("nan")
    for g in groups:
        if g["n"] == 1:
            g["D_se"] = rel_sd_hiT * g["D"]
            g["D_se_src"] = f"median per-replica rel. SD of n>=3 groups at T>={D_SE_REF_TMIN} K ({100*rel_sd_hiT:.0f}%)"
        else:
            g["D_se_src"] = "replica SEM"
        g["regime"] = msd_regime(float(np.median(g["msd_end"])))

    # Arrhenius on D, T >= ARR_TMIN (900 K for n12; None = not fitted, an author decision in runs_config.json)
    arr = {}
    for comp in SYSTEMS:
        gs = [g for g in groups if g["comp"] == comp and ARR_TMIN is not None and g["T_nom"] >= ARR_TMIN]
        if len(gs) >= 3:
            arr[comp] = wls_arrhenius([g["T_eff"] for g in gs], [g["D"] for g in gs], [g["D_se"] for g in gs])
        else:
            arr[comp] = {}
            print(f"{comp}: Arrhenius fit of D skipped ({len(gs)} groups at T >= {ARR_TMIN}; needs 3)")
        lo = {g["T_nom"]: g for g in groups if g["comp"] == comp}
        # two-point low-T apparent Ea from D (500-700 K; 300 K excluded if non-diffusive)
        def ea2(a, b):
            return -np.log(lo[b]["D"] / lo[a]["D"]) / (1 / lo[b]["T_eff"] - 1 / lo[a]["T_eff"]) * k_B_eV * 1e3
        if 500 in lo and 700 in lo:
            arr[comp]["Ea_500_700_meV"] = float(ea2(500, 700))
        if 300 in lo and 500 in lo:
            arr[comp]["Ea_300_500_meV"] = float(ea2(300, 500))
    a13, a15 = arr.get("1:1.3", {}), arr.get("1:1.5", {})
    if "Ea_meV" in a13 and "Ea_meV" in a15:
        gap = a15["Ea_meV"] - a13["Ea_meV"]
        gap_se = np.hypot(a13["Ea_se_meV"], a15["Ea_se_meV"])
        arr["gap"] = dict(meV=float(gap), se_meV=float(gap_se), z=float(gap / gap_se),
                          p_two_sided=float(2 * stats.norm.sf(abs(gap / gap_se))))
        g_o = a15["Ea_ols_meV"] - a13["Ea_ols_meV"]
        s_o = np.hypot(a13["Ea_ols_se_meV"], a15["Ea_ols_se_meV"])
        arr["gap_ols"] = dict(meV=float(g_o), se_meV=float(s_o), z=float(g_o / s_o),
                              p_two_sided=float(2 * stats.norm.sf(abs(g_o / s_o))))

    # composition comparison of eta at each T. If either point is a lower bound, its fitted eta_inf is not
    # a usable estimate, so both compositions are compared by the running integral at the common window
    # end, eta(t_max) (same relative SE); pairs with a lower bound and different windows are not compared.
    comp_cmp = []
    for T_nom in TEMPS:
        g3 = next((g for g in groups if g["comp"] == "1:1.3" and g["T_nom"] == T_nom), None)
        g5 = next((g for g in groups if g["comp"] == "1:1.5" and g["T_nom"] == T_nom), None)
        if g3 is None or g5 is None:          # temperature run for one composition only
            continue
        lb = "lower bound" in (g3["flag"], g5["flag"])
        if lb and abs(g3["t_max"] - g5["t_max"]) > 1e-6:
            comp_cmp.append(dict(T_nom=T_nom, estimator="not comparable (lower bound, different windows)"))
            continue
        key_eta = "eta_obs" if lb else "eta_inf"
        e3, e5 = g3[key_eta], g5[key_eta]
        dl = np.log(e5 / e3)
        sel = np.hypot(g3["rel_se"], g5["rel_se"])
        comp_cmp.append(dict(T_nom=T_nom, estimator=f"eta(t_max = {g3['t_max']:.1f} ps)" if lb else "eta_inf",
                             eta_13=e3, eta_15=e5, ratio=e5 / e3,
                             z_log=float(dl / sel), p=float(2 * stats.norm.sf(abs(dl / sel))),
                             D_ratio=g3["D"] / g5["D"],
                             zD=float(np.log(g3["D"] / g5["D"]) / np.hypot(g3["D_se"] / g3["D"], g5["D_se"] / g5["D"]))))

    # Yeh-Hummer finite-size correction (cubic box, xi = 2.837297)
    for g in groups:
        L = SYSTEMS[g["comp"]]["L"] * 1e-10
        eta_SI = g["eta_inf"] * 1e-3
        dD = 2.837297 * 1.380649e-23 * g["T_eff"] / (6 * np.pi * eta_SI * L) * 1e8   # m^2/s -> A^2/ps
        g["D_YH_corr"] = float(dD)

    thermo = thermostat_control() if _TC else None

    json.dump(dict(groups=groups, arrhenius=arr, composition=comp_cmp, thermostat=thermo,
                   D_rel_sd_hiT=rel_sd_hiT), open(os.path.join(OUT, "reanalysis_v2.json"), "w"),
              indent=1, default=float)
    print(f"\nArrhenius D (T>={ARR_TMIN}):", json.dumps(arr, indent=1, default=float))
    print("\nComposition (eta 1:1.5 / 1:1.3):")
    for c in comp_cmp:
        if "ratio" not in c:
            print(f"  {c['T_nom']:5d}  {c['estimator']}")
            continue
        print(f"  {c['T_nom']:5d}  {c['eta_13']:8.3f} {c['eta_15']:8.3f}  ratio {c['ratio']:.2f}  z_log {c['z_log']:+.2f}  p {c['p']:.2f}"
              f"   D13/D15 {c['D_ratio']:.2f} zD {c['zD']:+.2f}   [{c['estimator']}]")
    if thermo is not None:
        print("\nThermostat:", json.dumps(thermo["tests"], indent=1))
        print({k: (v["pooled_zom"], v["pooled_single"], v["b"]) for k, v in thermo.items() if k != "tests"})
    print(f"\nD regime (D_method {D_METHOD}):")
    for g in groups:
        print(f"  {g['comp']} {g['T_nom']:5d} D={g['D']:.4f}±{g['D_se']:.4f} msd_end={np.median(g['msd_end']):6.1f} "
              f"rise={np.median(g['msd_rise']):6.2f} loglog={np.median(g['loglog']):.2f} {g['regime']} "
              f"YH={g['D_YH_corr']:.4f} ({100*g['D_YH_corr']/g['D']:.0f}%)")


if __name__ == "__main__":
    main()
