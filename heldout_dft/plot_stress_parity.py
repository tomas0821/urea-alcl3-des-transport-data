#!/usr/bin/env python3
"""Stress parity on the 60 held-out DFT single points (2026-12-14): (a) shear components xy/xz/yz, (b) isotropic
configurational pressure, DeepMD (stage-2b model 0) vs DFT, both compositions. Style follows plot_parity.py.
Usage: plot_stress_parity.py DPTEST NPY OUTDIR   (DPTEST = dptest_v3/heldout/model_0, NPY = heldout_npy)"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

EV_A3_TO_GPA = 160.21766
COL = {"1:1.3": "#4f97e8", "1:1.5": "#f47230"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FONTS = "/home/tomas/.venvs/structviz/fonts"
if os.path.isdir(FONTS):
    for p in glob.glob(os.path.join(FONTS, "*.ttf")):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

dptest, npy, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
shear = {c: [[], []] for c in COL}; press = {c: [[], []] for c in COL}
for vf in sorted(glob.glob(os.path.join(dptest, "heldout_*.v.out"))):
    tag = os.path.basename(vf)[len("heldout_"):-len(".v.out")].replace("p", ".")
    comp = "1:" + re.match(r"1-(1\.\d)", tag).group(1)
    v = np.atleast_2d(np.loadtxt(vf))
    box = np.vstack([np.load(b) for b in sorted(glob.glob(os.path.join(npy, tag, "set.*", "box.npy")))])
    vol = np.abs(np.linalg.det(box.reshape(-1, 3, 3)))
    s_dft, s_dp = v[:, :9] / vol[:, None] * EV_A3_TO_GPA, v[:, 9:] / vol[:, None] * EV_A3_TO_GPA
    shear[comp][0].extend(s_dft[:, [1, 2, 5]].ravel()); shear[comp][1].extend(s_dp[:, [1, 2, 5]].ravel())
    press[comp][0].extend(s_dft[:, [0, 4, 8]].mean(1)); press[comp][1].extend(s_dp[:, [0, 4, 8]].mean(1))

fig, axes = plt.subplots(1, 2, figsize=(170 / 25.4, 82 / 25.4))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.17, wspace=0.3)
for i, (ax, data, lab) in enumerate(zip(axes, (shear, press),
                                        ("shear stress component (GPa)", "configurational pressure (GPa)"))):
    allv = np.concatenate([np.r_[x, y] for x, y in data.values()])
    lo, hi = allv.min(), allv.max(); pad = 0.06 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.7, zorder=0)
    txt = []
    for comp, (x, y) in data.items():
        x, y = np.array(x), np.array(y)
        ax.scatter(x, y, s=12, color=COL[comp], edgecolor="white", linewidth=0.4, label=f"urea:AlCl$_3$ = {comp}", zorder=2)
        if i == 0:
            k = x @ y / (x @ x); r2 = 1 - np.sum((y - k * x) ** 2) / np.sum((y - y.mean()) ** 2)
            txt.append(f"{comp}: slope {k:.3f}, R$^2$ {r2:.3f}, RMSE {np.sqrt(np.mean((y - x) ** 2)):.3f} GPa")
        else:
            txt.append(f"{comp}: mean offset {np.mean(y - x):+.2f} GPa")
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
    ax.text(0.04, 0.96, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
    ax.set_xlabel("DFT " + lab, color=INK); ax.set_ylabel("DeepMD " + lab, color=INK)
    ax.grid(True, color=GRID, lw=0.5); ax.tick_params(colors=INK, labelsize=7)
    for s in ax.spines.values():
        s.set_color(INK)
    ax.legend(frameon=False, fontsize=6.8, loc="lower right", handletextpad=0.2)
    ax.text(-0.2, 1.04, "(a)" if i == 0 else "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.savefig(os.path.join(out, "figS_stress_parity_heldout.png"), dpi=400, facecolor="white")
print("wrote", os.path.join(out, "figS_stress_parity_heldout.png"))
