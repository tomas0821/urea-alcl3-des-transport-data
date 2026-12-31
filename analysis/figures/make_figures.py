"""make_figures.py (2026-12-23): the new main-text figures of the v3 manuscript.

  fig_structure  OVITO renders of render_structure.py composed with labels (run that script first)
  fig_msd        all-atom MSD per temperature, regime thresholds of Section 2.4, the D fit window
  fig_gk         replica-mean running Green-Kubo integrals with the decay-model fits at 300, 500 and 900 K
Same data and helpers as the analysis pipeline (reanalysis_eta_v2.py, campaign v3, analysis/results/).
Run: python3 analysis/figures/make_figures.py (writes fig_*.png/.pdf in analysis/figures/)"""
import json
import os
import sys
import numpy as np

os.environ.setdefault("ANALYSIS_CAMPAIGN", "v3")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                     # analysis/
sys.path.insert(0, ROOT)
os.environ.setdefault("REANALYSIS_OUT", os.path.join(HERE, "_pipeline_scratch"))   # nothing is written by the import
import reanalysis_eta_v2 as R                                                         # noqa: E402
import matplotlib                                                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                        # noqa: E402
from matplotlib import font_manager                                                    # noqa: E402
from matplotlib.lines import Line2D                                                    # noqa: E402
from matplotlib.patches import Patch                                                   # noqa: E402

FONTS = os.path.expanduser("~/.venvs/structviz/fonts")
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    if os.path.exists(os.path.join(FONTS, f)):
        font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
                     "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.default": "regular", "legend.frameon": False})
MM = 1 / 25.4
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"1:1.3": "#257de0", "1:1.5": "#f47230"}                       # as reanalysis_v2_outputs.py
TEMPS = (300, 500, 600, 700, 800, 900)
# ordinal temperature ramps (light = 300 K, dark = 900 K); both pass the dataviz validator (--ordinal, light)
RAMP = {"1:1.3": ["#7fb9da", "#549fcd", "#3383be", "#1966ad", "#084d96", "#08306b"],
        "1:1.5": ["#fd9a4e", "#f77b28", "#e85d0c", "#cd4401", "#a43503", "#852904"]}
J = json.load(open(os.path.join(ROOT, "results", "reanalysis_v2.json")))
GRP = {(g["comp"], g["T_nom"]): g for g in J["groups"]}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=600, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom", color=INK)


# ----------------------------------------------------------------------------- structure
def crop(img, pad=8):
    """Crop a white-background render to its content."""
    m = (img[..., :3] < 0.985).any(-1)
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return img[y0:y1, x0:x1]


def fig_structure():
    S = json.load(open(os.path.join(HERE, "structure_species.json")))
    fig = plt.figure(figsize=(170 * MM, 150 * MM))
    for k, (comp, title) in enumerate((("1-1.3", "urea:AlCl$_3$ = 1:1.3"), ("1-1.5", "1:1.5"))):
        ax = fig.add_axes([0.01 + 0.5 * k, 0.32, 0.48, 0.565])
        ax.imshow(crop(plt.imread(os.path.join(HERE, f"cell_{comp}.png"))))
        ax.set_axis_off()
        s = S[comp]
        fig.text(0.25 + 0.5 * k, 0.895, f"{title}, 300 K", ha="center", fontsize=8, color=INK)
        panel_label(ax, "(a)" if k == 0 else "(b)", x=0.04, y=0.97)
    handles = [Patch(fc="#ec4647", ec="#555555", lw=0.4, label="cation (net charge > 0)"),
               Patch(fc="#cccccc", ec="#555555", lw=0.4, label="neutral"),
               Patch(fc="#6a4ce2", ec="#555555", lw=0.4, label="anion (net charge < 0)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=7.5,
               handlelength=1.2, columnspacing=1.6, title="Al polyhedra by species charge", title_fontsize=7.5)
    names = [("AlCl3_urea", "AlCl$_3$(urea)", "#cccccc"), ("Al2Cl6_urea", "Al$_2$Cl$_6$(urea)", "#cccccc"),
             ("AlCl2_urea2", "[AlCl$_2$(urea)$_2$]$^+$", "#ec4647"), ("AlCl4", "[AlCl$_4$]$^-$", "#6a4ce2"),
             ("Al2Cl7", "[Al$_2$Cl$_7$]$^-$", "#6a4ce2")]
    w = 0.196
    imgs = [plt.imread(os.path.join(HERE, f"species_{n}.png")) for n, _, _ in names]
    box = [np.where((im[..., :3] < 0.985).any(-1)) for im in imgs]
    y0 = min(b[0].min() for b in box) - 10; y1 = max(b[0].max() for b in box) + 10
    x0 = min(b[1].min() for b in box) - 10; x1 = max(b[1].max() for b in box) + 10
    for i, (n, lab, c) in enumerate(names):
        ax = fig.add_axes([0.01 + i * (w + 0.002), 0.07, w, 0.22])
        ax.imshow(imgs[i][y0:y1, x0:x1])
        ax.set_axis_off()
        tx = ax.text(0.5, -0.02, lab, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK)
        ax.annotate("\u25A0", xy=(0, 0.5), xycoords=tx, xytext=(-2, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=9, color=c, fontfamily="DejaVu Sans")
        if i == 0:
            panel_label(ax, "(c)", x=0.06, y=0.97)
    el = [("Al", "#b39cdb"), ("Cl", "#3db54a"), ("C", "#404040"), ("N", "#2b54d9"), ("O", "#d92121"), ("H", "#f5f5f5")]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, mfc=c, mec="#555555", mew=0.4, label=e) for e, c in el],
               loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=6, fontsize=7.5, handletextpad=0.3, columnspacing=1.4)
    save(fig, "fig_structure")


# ----------------------------------------------------------------------------- MSD
def multi_origin_msd(path):
    steps, L, types, X = R.read_dump(path)
    L = L[0]
    dX = np.diff(X, axis=0); dX -= L * np.round(dX / L)
    U = np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])
    m = np.array([R.MASS_BY_TYPE[t] for t in types])
    com = (U * m[None, :, None]).sum(1) / m.sum(); U -= (com - com[0])[:, None, :]
    t = (steps - steps[0]) * R.dt
    nlag = (len(t) - 1) // 2
    mo = np.array([0.0] + [((U[k:] - U[:-k]) ** 2).sum(-1).mean() for k in range(1, nlag + 1)])
    return t[:nlag + 1], mo, t[-1]


def fig_msd():
    fig, axs = plt.subplots(1, 2, figsize=(170 * MM, 72 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.9, bottom=0.16, wspace=0.12)
    out = {}
    for ax, comp in zip(axs, ("1:1.3", "1:1.5")):
        s = R.SYSTEMS[comp]
        windows = {}
        for j, T in enumerate(TEMPS):
            labs = s["replica_groups"][T]
            so = [R.read_msd(R.run_files(s["data_dir"], l)[2]) for l in labs]
            n = min(len(x[0]) for x in so)
            t_so = so[0][0][:n] * R.dt
            m_so = np.median([x[1][:n] for x in so], axis=0)        # median over runs, as the regime of Section 2.4
            T_run = t_so[-1]
            windows.setdefault(round(T_run), []).append(T)
            ax.plot(t_so[t_so > 0], m_so[t_so > 0], color=RAMP[comp][j], lw=1.0, label=f"{T} K")
            out[f"{comp}/{T}"] = dict(msd_end_median=float(m_so[-1]), regime=GRP[(comp, T)]["regime"], T_run=float(T_run))
        for y, lab in ((16, "RMS 4 Å"), (36, "RMS 6 Å")):
            ax.axhline(y, color=MUTED, lw=0.6, ls=":")
            ax.text(0.03, y * 1.1, lab, fontsize=6.5, color=MUTED)
        tt = np.array([0.5, 5.0])
        ax.plot(tt, 0.04 * tt / tt[0], color=INK, lw=0.6, ls="--")
        ax.text(tt[1] * 1.15, 0.04 * tt[1] / tt[0], "slope 1", fontsize=6.5, color=INK, va="center")
        for k, (Tr, Ts) in enumerate(sorted(windows.items())):         # the lag window of the D fit, T_run/4 to T_run/2
            y = 0.016 if k == 0 else 0.026
            ax.plot([Tr / 4, Tr / 2], [y, y], color=INK, lw=2.2, solid_capstyle="butt")
            lab = "D fit" if len(windows) == 1 else ("D fit, " + ("300 K" if Ts == [300] else "500–900 K"))
            ax.text(Tr / 4 / 1.12, y, lab, fontsize=6.5, color=INK, ha="right", va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.02, 400); ax.set_ylim(0.01, 300)
        ax.set_xlabel("t (ps)")
        ax.set_title("urea:AlCl$_3$ = " + comp if comp == "1:1.3" else comp, fontsize=8, color=INK, pad=3)
        ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[::-1], l[::-1], loc="lower right", fontsize=7, handlelength=1.4, labelspacing=0.25,
                  bbox_to_anchor=(1.0, 0.13))
    axs[0].set_ylabel("all-atom MSD (Å$^2$)")
    panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
    save(fig, "fig_msd")
    json.dump(out, open(os.path.join(HERE, "fig_msd_check.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- Green-Kubo running integrals
def logsample(t, y, n=600):
    idx = np.unique(np.clip(np.round(np.geomspace(1, len(t) - 1, n)).astype(int), 1, len(t) - 1))
    return t[idx], y[idx]


def fig_gk():
    fz = json.load(open(os.path.join(ROOT, "results", "firstzero_pressure.json")))
    fig, axs = plt.subplots(1, 3, figsize=(170 * MM, 66 * MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.76, bottom=0.17, wspace=0.16)
    check = {}
    for ax, T in zip(axs, (300, 500, 900)):
        for comp in ("1:1.3", "1:1.5"):
            s = R.SYSTEMS[comp]; V = s["L"] ** 3
            reps = [R.replica_eta_running(s["data_dir"], l, V) for l in s["replica_groups"][T]]
            t = reps[0][0]; m = np.mean([r[1] for r in reps], axis=0)
            g = GRP[(comp, T)]; z = g["zom"]
            ts, ms = logsample(t, m)
            ax.plot(ts, ms, color=COL[comp], lw=1.3)
            tf = np.geomspace(0.01, 2000, 400)                   # the fit starts at 10 fs (SUB = 40 samples)
            ax.plot(tf[tf <= g["t_max"]], R.zom_double(tf[tf <= g["t_max"]], z["A"], z["alpha"], z["tau1"], z["tau2"]),
                    color=INK, lw=0.7, ls="--")
            ax.plot(tf[tf >= g["t_max"]], R.zom_double(tf[tf >= g["t_max"]], z["A"], z["alpha"], z["tau1"], z["tau2"]),
                    color=INK, lw=0.7, ls=":")
            filled = g["flag"] == "plateau"                     # open = extrapolated or lower bound, as in the eta-D figure
            ax.plot([1500], [g["eta_inf"]], marker="<", ms=4.5, color=COL[comp], mfc=COL[comp] if filled else "white",
                    mew=1.0, clip_on=False)
            f = fz[f"{comp}/{T}"]
            ax.plot([f["t0_fs_mean_sacf"] / 1000], [f["eta_t0_mean_sacf"]], marker="x", ms=5, mew=1.1, color=COL[comp])
            check[f"{comp}/{T}"] = dict(eta_tmax=float(m[-1]), eta_obs_json=g["eta_obs"], eta_inf=g["eta_inf"],
                                        flag=g["flag"], t_max=g["t_max"], first_zero=f["eta_t0_mean_sacf"])
        ax.axvline(GRP[("1:1.3", T)]["t_max"], color=MUTED, lw=0.6, ls="-", zorder=0)
        ax.text(GRP[("1:1.3", T)]["t_max"] * 0.88, 0.014, "t$_{max}$", fontsize=6.5, color=MUTED, ha="right")
        flags = {GRP[(c, T)]["flag"] for c in ("1:1.3", "1:1.5")}
        ax.set_title(f"{T} K: {' / '.join(sorted(flags))}", fontsize=8, color=INK, pad=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-3, 2000); ax.set_ylim(0.01, 400)
        ax.set_xlabel("t (ps)")
        ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
    axs[0].set_ylabel("η(t) (mPa·s)")
    for ax, l in zip(axs, "abc"):
        panel_label(ax, f"({l})")
    h = [Line2D([], [], color=COL["1:1.3"], lw=1.3, label="urea:AlCl$_3$ = 1:1.3"),
         Line2D([], [], color=COL["1:1.5"], lw=1.3, label="1:1.5"),
         Line2D([], [], color=INK, lw=0.7, ls="--", label="decay-model fit"),
         Line2D([], [], color=INK, lw=0.7, ls=":", label="fit beyond t$_{max}$"),
         Line2D([], [], color=MUTED, marker="x", ls="", ms=5, mew=1.1, label="first zero crossing of the SACF"),
         Line2D([], [], color=MUTED, marker="<", ls="", ms=4.5, label="fitted η, plateau"),
         Line2D([], [], color=MUTED, marker="<", ls="", ms=4.5, mfc="white", mew=1.0, label="extrapolated")]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.53, 1.01), handlelength=1.8,
               columnspacing=1.2)
    save(fig, "fig_gk")
    json.dump(check, open(os.path.join(HERE, "fig_gk_check.json"), "w"), indent=1)


if __name__ == "__main__":
    which = sys.argv[1:] or ["structure", "msd", "gk"]
    for w in which:
        {"structure": fig_structure, "msd": fig_msd, "gk": fig_gk}[w]()
