"""Figs. S1-S2: energy and force parity of the production potential (graph_finalretrain_new.pb =
dpgen/production_model/graph-compress.pb) on the six AIMD reference sets, from the per-frame output of
`dp test` job 145961 (2026-11-21), copied to potential_validation/dptest_145961/.

These sets are in the training data (sampled at 10%), so the test is in-sample, as Table S1 states. All
5,118 frames are plotted, including the exact duplicates from restarted AIMD segments (1,770 unique),
so the RMSEs match Table S1. Writes paper_assets/figures/figS1_parity_energy_prod.png and
figS2_parity_force_prod.png."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# dp test output directory: argument 1 (e.g. potential_validation/dptest_v3 for the stage-2b model), default the
# 2026-11-21 production model.
import sys
D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "potential_validation", "dptest_145961")
# output directory: argument 2, default the manuscript figure folder
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(ROOT, "paper_assets", "figures")
os.makedirs(OUT, exist_ok=True)
SYS = {"1:1.3": [("sys1", 700), ("sys2", 900), ("sys3", 1200)],
       "1:1.5": [("sys4", 700), ("sys5", 900), ("sys6", 1200)]}
# one hue per composition (as in Fig. 2), light -> dark with AIMD temperature
SHADE = {"1:1.3": ["#9cc5f3", "#4f97e8", "#1a5fb0"], "1:1.5": ["#f9b98f", "#f47230", "#b4471a"]}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MM = 1 / 25.4

FONTS = "/home/tomas/.venvs/structviz/fonts"
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    p = os.path.join(FONTS, f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.default": "regular"})


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------- Fig. S1: energy per atom
fig, axs = plt.subplots(1, 2, figsize=(170 * MM, 92 * MM))
fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.3, wspace=0.3)
for ax, (comp, systems) in zip(axs, SYS.items()):
    es = [np.loadtxt(os.path.join(D, f"{tag}.e_peratom.out")) for tag, _ in systems]
    ref = np.mean(np.vstack(es)[:, 0])            # energies shown relative to the mean DFT energy
    allv = []
    for e, (tag, T), col in zip(es, systems, SHADE[comp]):
        x, y = 1000 * (e[:, 0] - ref), 1000 * (e[:, 1] - ref)
        allv.append(np.concatenate([x, y]))
        d = y - x
        ax.plot(x, y, "o", ms=2.5, mfc=col, mec="white", mew=0.3, ls="",
                label=f"{T} K: offset {d.mean():+.1f}, SD {d.std():.2f} meV/atom")
    a = np.concatenate(allv)
    lo, hi = a.min(), a.max()
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.7, zorder=0)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("DFT energy − mean (meV/atom)", color=INK)
    ax.set_ylabel("DeepMD energy − mean DFT (meV/atom)", color=INK)
    ax.set_title(f"urea:AlCl$_3$ = {comp}", fontsize=8.5, color=INK)
    ax.grid(True, color=GRID, lw=0.5)
    ax.tick_params(colors=INK, labelsize=7)
    # legend under the axes: with the stage-2b model the points fill the lower corner
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), handletextpad=0.2)
for i, ax in enumerate(axs):
    ax.text(-0.2, 1.04, "(a)" if i == 0 else "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.savefig(os.path.join(OUT, "figS1_parity_energy_prod.png"), dpi=400, facecolor="white")

# ---------------------------------------------------------------- Fig. S2: force components
fig, axs = plt.subplots(1, 2, figsize=(170 * MM, 80 * MM))
fig.subplots_adjust(left=0.09, right=0.9, top=0.9, bottom=0.15, wspace=0.3)
lim = 0
data = {}
for comp, systems in SYS.items():
    rows = [np.loadtxt(os.path.join(D, f"{tag}.f.out")) for tag, _ in systems]
    data[comp] = (rows, systems)
    lim = max(lim, max(np.abs(r).max() for r in rows))
lim = np.ceil(lim)
for ax, comp in zip(axs, SYS):
    rows, systems = data[comp]
    f = np.vstack(rows)
    ref, pred = f[:, :3].ravel(), f[:, 3:].ravel()
    h = ax.hist2d(ref, pred, bins=220, range=[[-lim, lim], [-lim, lim]], norm=LogNorm(), cmap="Blues", cmin=1)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.6)
    txt = "\n".join(f"{T} K: {rmse(r[:, :3], r[:, 3:]):.3f} eV/Å" for r, (_, T) in zip(rows, systems))
    ax.text(0.04, 0.96, "RMSE\n" + txt, transform=ax.transAxes, va="top", fontsize=6.8, color=INK)
    ax.set_xlabel("DFT force component (eV/Å)", color=INK)
    ax.set_ylabel("DeepMD force component (eV/Å)", color=INK)
    ax.set_title(f"urea:AlCl$_3$ = {comp}", fontsize=8.5, color=INK)
    ax.set_aspect("equal")
    ax.tick_params(colors=INK, labelsize=7)
cb = fig.colorbar(h[3], ax=axs, fraction=0.025, pad=0.02)
cb.set_label("components per bin", color=INK, fontsize=7)
cb.ax.tick_params(labelsize=6.5)
for i, ax in enumerate(axs):
    ax.text(-0.22, 1.04, "(a)" if i == 0 else "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.savefig(os.path.join(OUT, "figS2_parity_force_prod.png"), dpi=400, facecolor="white")
print("wrote figS1_parity_energy_prod.png, figS2_parity_force_prod.png")
