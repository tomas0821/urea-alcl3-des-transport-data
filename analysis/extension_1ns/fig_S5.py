"""Fig. S5 (2026-12-30): 1:1.3 at 500 K, the twelve runs extended to 1 ns.
(a) replica-mean running Green-Kubo integral (mean ± SE): first 125 ps of each run (to 62.5 ps) vs the full 1 ns
    runs (to 300 ps), from the 2.5 fs shear stresses (as longer_windows_final.py); dotted: fitted eta of Table 2.
(b) replica-mean multi-origin all-atom MSD (unwrapped, COM removed, as reanalysis_eta_v2.replica_D_multi) from the
    first 125 ps (lags to 62.5 ps) and the full 1 ns (lags to 500 ps), with the D-fit lag windows T_run/4-T_run/2.
Also eta(25 ps) and eta(62.5 ps) of each 125 ps segment of the joined runs (numbers for the caption) -> fig_S5.json.
Run after longer_windows_final.py. Writes fig_S5.png/.pdf, fig_S5.json and fig_S5_data.npz (cache) to results_rerun/."""
import os, sys, json, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)          # ROOT = analysis/
DATA = os.path.normpath(os.path.join(ROOT, "..", "md", "extension_1ns", "1-1.3", "T500"))  # the 1 ns runs
OUTD = os.path.join(HERE, "results_rerun"); os.makedirs(OUTD, exist_ok=True)
os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3"); os.environ["REANALYSIS_OUT"] = os.path.join(OUTD, "ra_out")
sys.path.insert(0, os.path.join(ROOT, "figures"))
_cwd = os.getcwd(); import make_figures as F; os.chdir(_cwd)
R, plt = F.R, F.plt
s = R.SYSTEMS["1:1.3"]; V = s["L"] ** 3
labs = [l.split("/")[1] for l in s["replica_groups"][500]]


def acf(x, L):
    n = len(x); f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:L + 1] / (n - np.arange(L + 1))


def running(P, Teff, wmax):
    dts = 100 * R.dt; L = int(round(wmax / dts))
    C = np.mean([acf(P[:, k], L) for k in range(1, 4)], axis=0)
    run = np.concatenate([[0.0], np.cumsum((C[1:] + C[:-1]) / 2 * dts)])
    return np.arange(L + 1) * dts, V / (R.kB_bar * Teff) * run * 1e-7 * 1e3


def unwrap(path):
    steps, L, types, X = R.read_dump(path)
    L = L[0]
    dX = np.diff(X, axis=0); dX -= L * np.round(dX / L)
    U = np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])
    m = np.array([R.MASS_BY_TYPE[t] for t in types])
    com = (U * m[None, :, None]).sum(1) / m.sum(); U -= (com - com[0])[:, None, :]
    return (steps - steps[0]) * R.dt, U


def mo_msd(U, nlag):
    return np.array([0.0] + [((U[k:] - U[:-k]) ** 2).sum(-1).mean() for k in range(1, nlag + 1)])


# ---- per-segment eta and MSD curves (cached in fig_S5_data.npz; delete it to recompute)
PIECE = 50000                                        # 125 ps of 2.5 fs samples
CACHE = os.path.join(OUTD, "fig_S5_data.npz")
seg = {}; M1, M8, E1 = [], [], []
for r in ([] if os.path.exists(CACHE) else labs):
    d = os.path.join(DATA, r)
    P = np.loadtxt(os.path.join(d, "shear_pressures.dat"), comments="#")
    assert len(P) == 400001 and np.all(np.diff(P[:, 0]) == 100), r
    Teff = R.read_log_teff(os.path.join(d, "log.lammps"))
    for k in range(8):
        t, e = running(P[k * PIECE:(k + 1) * PIECE + 1], Teff, 62.5)
        i25, i62 = np.searchsorted(t, 25 - 1e-9), np.searchsorted(t, 62.5 - 1e-9)
        seg.setdefault(k + 1, []).append((e[i25], e[i62]))
    # gray curve of (a): the first 125 ps with T_eff of the 125 ps run of Table 2 (md/production), window 125 ps
    T125 = R.replica_eta_running(s["data_dir"], "T500/" + r, V)[2]
    t125, e125 = running(P[:PIECE + 1], T125, 125.0); E1.append(e125)
    tf, U = unwrap(os.path.join(d, "dump.lammpstrj"))
    assert len(tf) == 401 and abs(tf[1] - 2.5) < 1e-6, r
    M1.append(mo_msd(U[:51], 25)); M8.append(mo_msd(U, 200))
    print(r, "done", flush=True)
if os.path.exists(CACHE):
    z = np.load(CACHE); M1, M8, SEG, E1, t125 = z["M1"], z["M8"], z["SEG"], z["E1"], z["t125"]
    seg = {k + 1: [tuple(x) for x in SEG[k]] for k in range(8)}
else:
    M1, M8, E1 = np.array(M1), np.array(M8), np.array(E1)
    np.savez_compressed(CACHE, M1=M1, M8=M8, SEG=np.array([seg[k + 1] for k in range(8)]), E1=E1, t125=t125)
out = {"segments": {}}
print(f"{'seg':>3} {'eta25':>12} {'eta62.5':>12}")
for k in sorted(seg):
    a = np.array(seg[k]); m = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
    out["segments"][k] = dict(n=len(a), eta25=[float(m[0]), float(se[0])], eta62=[float(m[1]), float(se[1])])
    print(f"{k:3d} {m[0]:6.1f} ±{se[0]:4.1f} {m[1]:6.1f} ±{se[1]:4.1f}")
t1, t8 = np.arange(26) * 2.5, np.arange(201) * 2.5
out["msd"] = {"125ps_at_62.5": float(M1.mean(0)[-1]), "1ns_at_500": float(M8.mean(0)[-1]),
              "1ns_at_62.5": float(M8.mean(0)[25])}
json.dump(out, open(os.path.join(OUTD, "fig_S5.json"), "w"), indent=1)

# ---- figure
p1 = {"t": t125, "E_p1": E1}
lw = np.load(os.path.join(OUTD, "longer_windows_final_running.npz"))
j = json.load(open(os.path.join(OUTD, "longer_windows_final.json")))
GREY, BLUE = "#9a9a9a", F.COL["1:1.3"]
fig, axs = plt.subplots(1, 2, figsize=(170 * F.MM, 66 * F.MM))
fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.17, wspace=0.25)
ax = axs[0]
for t, E, c, lab, tend in ((p1["t"], p1["E_p1"], GREY, "first 125 ps of each run", 62.5),
                           (lw["t"], lw["E"], BLUE, "full 1 ns runs", 300.0)):
    k = int(np.searchsorted(t, tend - 1e-9)) + 1
    m = E[:, :k].mean(0); se = E[:, :k].std(0, ddof=1) / np.sqrt(len(E))
    ax.fill_between(t[:k], m - se, m + se, color=c, alpha=0.18, lw=0); ax.plot(t[:k], m, color=c, lw=1.2, label=lab)
ax.axhline(17.5, color=F.MUTED, lw=0.7, ls=":")
ax.text(298, 16.6, "fitted η, Table 2", color=F.MUTED, fontsize=6.5, ha="right", va="top")
for w, dy in (("125.0", 3.0), ("250.0", 3.4)):
    q = j[w]
    ax.plot([float(w)], [q["eta_tmax"]], "o", ms=3, color=BLUE, mec="white", mew=0.6, zorder=5)
    ax.text(float(w), q["eta_tmax"] + dy, f"η({float(w):.0f} ps) = {q['eta_tmax']:.1f} ± {q['se']:.1f}",
            color=F.INK, fontsize=6.5, ha="center")
ax.set_xlim(0, 300); ax.set_ylim(0, 32); ax.set_xlabel("t (ps)"); ax.set_ylabel("η(t) (mPa·s)")
ax.grid(True, which="major", color=F.GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=7, handlelength=1.4)
ax = axs[1]
for t, M, c, lab in ((t1, M1, GREY, "first 125 ps of each run"), (t8, M8, BLUE, "full 1 ns runs")):
    m = M.mean(0); se = M.std(0, ddof=1) / np.sqrt(len(M))
    ax.fill_between(t[1:], (m - se)[1:], (m + se)[1:], color=c, alpha=0.18, lw=0)
    ax.plot(t[1:], m[1:], color=c, lw=1.2, label=lab)
for y, lab in ((16, "RMS 4 Å"), (36, "RMS 6 Å")):
    ax.axhline(y, color=F.MUTED, lw=0.6, ls=":"); ax.text(1.15, y * 1.07, lab, fontsize=6.5, color=F.MUTED)
tt = np.array([1.5, 10.0])
ax.plot(tt, 4.0 * tt / tt[0], color=F.INK, lw=0.6, ls="--")
ax.text(tt[1] * 1.15, 4.0 * tt[1] / tt[0], "slope 1", fontsize=6.5, color=F.INK, va="center")
for (a, b), y, lab in (((31.25, 62.5), 1.25, "D fit, 125 ps"), ((250, 500), 1.25, "D fit, 1 ns")):
    ax.plot([a, b], [y, y], color=F.INK, lw=2.2, solid_capstyle="butt")
    ax.text(np.sqrt(a * b), y * 1.18, lab, fontsize=6.5, color=F.INK, ha="center", va="bottom")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(1, 150)
ax.set_xlabel("t (ps)"); ax.set_ylabel("all-atom MSD (Å$^2$)")
ax.grid(True, which="major", color=F.GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=7, handlelength=1.4, bbox_to_anchor=(1.0, 0.12))
F.panel_label(axs[0], "(a)"); F.panel_label(axs[1], "(b)")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUTD, f"fig_S5.{ext}"), dpi=600, facecolor="white")
print("wrote", os.path.join(OUTD, "fig_S5.png"))
