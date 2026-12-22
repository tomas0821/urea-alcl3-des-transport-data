"""Tables and the candidate Figure 2 for the v2 re-analysis (reads <out_dir>/reanalysis_v2.json,
written by reanalysis_eta_v2.py). Writes only to the campaign's out_dir (reanalysis_v2/ for n12).
The campaign and its settings come from runs_config.json via reanalysis_eta_v2 (see README_analysis.md)."""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import reanalysis_eta_v2 as R

OUT = R.OUT
COMPARE_V1 = R.CAMPAIGN.get("compare_v1", False)   # v1 (first-zero) comparison: n12 campaign only
d = json.load(open(os.path.join(OUT, "reanalysis_v2.json")))
G = d["groups"]
V1 = {}
if COMPARE_V1:
    for line in open(os.path.join(ROOT, "paper_assets", "tables", "table_viscosity_corrected.csv")).read().splitlines()[1:]:
        c = line.split(",")
        V1[(c[0], int(c[1]))] = (float(c[5]), c[6], c[9])


def run_length_text(groups):
    """'125 ps; 250 ps at 300 K': the most common production length, then the exceptions by temperature."""
    from collections import Counter
    cnt = Counter(g["T_run"] for g in groups)
    common = cnt.most_common(1)[0][0]
    other = {}
    for g in groups:
        if g["T_run"] != common:
            other.setdefault(g["T_run"], set()).add(g["T_nom"])
    parts = [f"{common:g} ps"] + [f"{v:g} ps at {', '.join(str(T) for T in sorted(Ts))} K" for v, Ts in sorted(other.items())]
    return "; ".join(parts)


def fmt(x, nd):
    return f"{x:.{nd}f}"


def nd_for(x):
    return 0 if x >= 20 else (1 if x >= 2 else 2)


# ---------------------------------------------------------------- Table 2 (v2)
rows = ["| Comp. | T_nom (K) | n | T_eff (K) | η (mPa·s) ± SE | model range | η(t_max) | t_max/τ_slow | class | D (Å²/ps) ± SE | MSD_end (Å²) | MSD regime |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in G:
    k = nd_for(g["eta_inf"])
    lo, hi = min(g["eta_candidates"]), max(g["eta_candidates"])
    if g["flag"] == "lower bound":
        eta_s = f"≥ {fmt(g['eta_obs'], k)} ± {fmt(g['eta_obs_se'], k)} (fit {fmt(g['eta_inf'], k)})"
    else:
        eta_s = f"{fmt(g['eta_inf'], k)} ± {fmt(g['eta_se'], k)}"
    dse = "" if g["n"] > 1 else "*"
    rows.append(f"| {g['comp']} | {g['T_nom']} | {g['n']} | {g['T_eff']:.1f} | {eta_s} | {fmt(lo, k)}–{fmt(hi, k)} | "
                f"{fmt(g['eta_obs'], k)} | {g['t_over_tau']:.1f} | {g['flag']} | {g['D']:.4f} ± {g['D_se']:.4f}{dse} | "
                f"{np.median(g['msd_end']):.1f} | {g['regime']} |")
_mo = G[0].get("D_method") == "multi_origin"
_dtxt = (f"D: mean of per-replica fits of the all-atom MSD averaged over all time origins (frames every 2.5 ps), "
         f"lags {G[0]['D_window_frac'][0]:g}–{G[0]['D_window_frac'][1]:g} of the run; " if _mo
         else "D: mean of per-replica fits over the last 50% of the MSD; ")
note = ("\nη: ZOM double exponential fitted to the replica-mean running integral, weights 1/t^½. SE = max(replica SEM, "
        "Green–Kubo noise estimate 2√(t_w/3T_run)/√n" + (", SD of ln η over a replica bootstrap of the fit (plateau and "
        "extrapolated points)" if any(g.get("rel_se_boot") for g in G) else "") + "). Model range: ZOM and single "
        "exponential at b = 0 and ½. "
        "Class by t_max/τ_slow: plateau ≥ 3, extrapolated 1–3, lower bound < 1. "
        + _dtxt + f"SE = replica SEM; * n = 1, SE from the median "
        f"per-replica relative SD of the n ≥ 3 groups at T ≥ 900 K ({100*d['D_rel_sd_hiT']:.0f}%). "
        f"MSD regime by the median over replicas of the single-origin RMS displacement at the end of the run "
        f"({run_length_text(G)}): caged < 4 Å, onset 4–6 Å, "
        "diffusive > 6 Å.\n")
open(os.path.join(OUT, "table2_v2.md"), "w").write("\n".join(rows) + "\n" + note)

# ---------------------------------------------------------------- v1 -> v2 comparison (n12 only)
if COMPARE_V1:
    rows = ["| Comp. | T_nom | v1 η (model, flag) | v2 η ± SE (class) | change |", "|---|---|---|---|---|"]
    for g in G:
        e1, m1, f1 = V1[(g["comp"], g["T_nom"])]
        k = nd_for(g["eta_inf"])
        rows.append(f"| {g['comp']} | {g['T_nom']} | {e1:.3g} ({m1}, {f1}) | {fmt(g['eta_inf'], k)} ± {fmt(g['eta_se'], k)} "
                    f"({g['flag']}) | {100*(g['eta_inf']/e1-1):+.0f}% |")
    open(os.path.join(OUT, "v1_vs_v2.md"), "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- composition, thermostat, Arrhenius
rows = ["| T_nom (K) | η estimator | η 1:1.3 | η 1:1.5 | ratio 1.5/1.3 | z (ln η) | p | D 1:1.3/1:1.5 | z (ln D) |",
        "|---|---|---|---|---|---|---|---|---|"]
for c in d["composition"]:
    from scipy import stats
    if "ratio" not in c:
        rows.append(f"| {c['T_nom']} | {c['estimator']} | | | | | | | |")
        continue
    pD, pD_name = 2 * stats.norm.sf(abs(c["zD"])), "p"
    if R.CAMPAIGN_NAME != "n12":          # n = 4 groups: Welch t-test on the replica D, not the normal approximation
        r3, r5 = ([g["D_rep"] for g in G if g["comp"] == k and g["T_nom"] == c["T_nom"]][0] for k in ("1:1.3", "1:1.5"))
        pD, pD_name = float(stats.ttest_ind(r5, r3, equal_var=False).pvalue), "Welch p"
    rows.append(f"| {c['T_nom']} | {c['estimator']} | {c['eta_13']:.3g} | {c['eta_15']:.3g} | {c['ratio']:.2f} | {c['z_log']:+.2f} | {c['p']:.2f} | "
                f"{c['D_ratio']:.2f} | {c['zD']:+.2f} ({pD_name} {pD:.2f}) |")
open(os.path.join(OUT, "composition_v2.md"), "w").write("\n".join(rows) + "\n")

t = d["thermostat"]
if t is not None:
    rows = ["| Estimator | T_damp 0.1 ps (n=3) | T_damp 2.0 ps (n=3) | difference | Welch p | Welch p (ln) |", "|---|---|---|---|---|---|"]
    names = {"eta_obs_rep": "η(25 ps), per replica", "zom_rep": "ZOM fit, per replica", "single_rep": "single exp., per replica"}
    for k, v in t["tests"].items():
        rows.append(f"| {names[k]} | {v['tight_mean']:.2f} ± {v['tight_se']:.2f} | {v['weak_mean']:.2f} ± {v['weak_se']:.2f} | "
                    f"{100*v['rel_diff']:+.0f}% | {v['welch_p']:.2f} | {v['welch_p_log']:.2f} |")
    a, w = t["tight (Tdamp 0.1 ps)"], t["weak (Tdamp 2.0 ps)"]
    rows.append(f"| ZOM fit, pooled | {a['pooled_zom']:.2f} | {w['pooled_zom']:.2f} | {100*(w['pooled_zom']/a['pooled_zom']-1):+.0f}% | – | – |")
    open(os.path.join(OUT, "thermostat_v2.md"), "w").write("\n".join(rows) + "\n")

A = d["arrhenius"]
A13, A15 = A.get("1:1.3", {}), A.get("1:1.5", {})


def _ea(a, key, se=None):
    if key not in a:
        return "–"
    return f"{a[key]:.0f} ± {a[se]:.0f}" if se else f"{a[key]:.0f}"


def _gap(key):
    if key not in A:
        return "–"
    return f"{A[key]['meV']:.0f} ± {A[key]['se_meV']:.0f} (p {A[key]['p_two_sided']:.2f})"


TMIN_TXT = f"T ≥ {R.ARR_TMIN} K" if R.ARR_TMIN is not None else "not fitted (arrhenius_Tmin unset)"
rows = ["| | 1:1.3 | 1:1.5 | gap (1.5 − 1.3) |", "|---|---|---|---|",
        f"| Eₐ(D), {TMIN_TXT}, OLS ± SE (meV) | {_ea(A13, 'Ea_ols_meV', 'Ea_ols_se_meV')} | "
        f"{_ea(A15, 'Ea_ols_meV', 'Ea_ols_se_meV')} | {_gap('gap_ols')} |",
        f"| Eₐ(D), {TMIN_TXT}, WLS ± SE (meV) | {_ea(A13, 'Ea_meV', 'Ea_se_meV')} | "
        f"{_ea(A15, 'Ea_meV', 'Ea_se_meV')} | {_gap('gap')} |",
        f"| apparent Eₐ(D), 500–700 K (meV) | {_ea(A13, 'Ea_500_700_meV')} | {_ea(A15, 'Ea_500_700_meV')} | |",
        f"| apparent Eₐ(D), 300–500 K (meV; 300 K caged) | {_ea(A13, 'Ea_300_500_meV')} | {_ea(A15, 'Ea_300_500_meV')} | |"]
open(os.path.join(OUT, "arrhenius_v2.md"), "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- candidate Figure 2
FONTS = "/home/tomas/.venvs/structviz/fonts"
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    p = os.path.join(FONTS, f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.default": "regular"})
COL = {"1:1.3": "#257de0", "1:1.5": "#f47230"}
MK = {"1:1.3": "o", "1:1.5": "s"}
OFF = {"1:1.3": -9, "1:1.5": 9}


def offx(comp, g):
    """Horizontal offset for clarity: ±9 K, doubled at 300 K where the two compositions overlap."""
    return OFF[comp] * (2 if g["T_nom"] == 300 else 1)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MM = 1 / 25.4
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(170 * MM, 72 * MM))
fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.16, wspace=0.28)

for comp in ("1:1.3", "1:1.5"):
    gs = [g for g in G if g["comp"] == comp]
    for g in gs:
        x = g["T_eff"] + offx(comp, g)
        c = COL[comp]
        if g["flag"] == "lower bound":
            y = g["eta_obs"]
            ax1.annotate("", xy=(x, y * 1.6), xytext=(x, y * 1.12),
                         arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=7), zorder=3)
            ax1.plot(x, y, marker="^", ms=6.5, mfc="white", mec=c, mew=1.2, ls="", zorder=4)
        else:
            y, r = g["eta_inf"], g["rel_se"]
            ax1.errorbar(x, y, yerr=[[y - y * np.exp(-r)], [y * np.exp(r) - y]], fmt="none", ecolor=c, elinewidth=0.9,
                         capsize=2, capthick=0.9, zorder=3)
            filled = g["flag"] == "plateau"
            ax1.plot(x, y, marker=MK[comp], ms=5.5, mfc=c if filled else "white", mec=c, mew=1.2, ls="", zorder=4)
        # D
        yD, sD = g["D"], g["D_se"]
        lo = yD - sD if yD - sD > 0 else yD * 0.5
        ax2.errorbar(g["T_eff"] + offx(comp, g), yD, yerr=[[yD - lo], [sD]], fmt="none", ecolor=c, elinewidth=0.9,
                     capsize=2, capthick=0.9, zorder=3)
        filled = g["regime"] == "diffusive"
        ax2.plot(g["T_eff"] + offx(comp, g), yD, marker=MK[comp], ms=5.5, mfc=c if filled else "white", mec=c, mew=1.2,
                 ls="", zorder=4)
    # connecting line through the central values, recessive
    ax1.plot([g["T_eff"] + offx(comp, g) for g in gs], [g["eta_obs"] if g["flag"] == "lower bound" else g["eta_inf"] for g in gs],
             color=COL[comp], lw=0.6, alpha=0.45, zorder=1)
    ax2.plot([g["T_eff"] + offx(comp, g) for g in gs], [g["D"] for g in gs], color=COL[comp], lw=0.6, alpha=0.45, zorder=1)

# v3 (2026-12-21, cold-round C11): Fig. 3 is dropped, so panel (b) carries the weighted 700-900 K Arrhenius fits
FIG1_V3 = R.CAMPAIGN_NAME != "n12"
if FIG1_V3 and R.ARR_TMIN is not None:
    ea_txt = []
    for comp in ("1:1.3", "1:1.5"):
        gs = [g for g in G if g["comp"] == comp and g["T_nom"] >= R.ARR_TMIN]
        if len(gs) < 3:
            continue
        T = np.array([g["T_eff"] for g in gs]); D = np.array([g["D"] for g in gs])
        c1 = np.polyfit(1 / T, np.log(D), 1, w=np.array([g["D"] / g["D_se"] for g in gs]))
        TT = np.linspace(min(T) - 40, max(T) + 40, 50)
        ax2.plot(TT, np.exp(np.polyval(c1, 1 / TT)), color=COL[comp], lw=1.0, zorder=2)
        aw = d["arrhenius"].get(comp, {})
        if "Ea_se_meV" in aw:
            ea_txt.append(f"{comp}: {-c1[0] * 8.617333e-5 * 1e3:.0f} ± {aw['Ea_se_meV']:.0f} meV")
    if ea_txt:
        ax2.text(0.97, 0.05, f"Eₐ(D), {R.ARR_TMIN}–{max(g['T_nom'] for g in G)} K\n" + "\n".join(ea_txt),
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=7, color=INK, linespacing=1.4)

# experimental viscosities (gray). 298 K values drawn 30 K left of 298 K for clarity (caption says so).
for T, eta, m in [(333, 24.25, "D"), (333, 26.89, "D")]:
    ax1.plot(T, eta, marker=m, ms=4.5, mfc=MUTED, mec="white", mew=0.5, ls="", zorder=5)
for eta, m, lab in [(113.8, "v", "1.2"), (87.1, "v", None), (88.9, "v", "1.4, 1.5"), (240.9, "P", "1.5")]:
    ax1.plot(268, eta, marker=m, ms=5, mfc=MUTED, mec="white", mew=0.5, ls="", zorder=5)

for ax in (ax1, ax2):
    ax.set_yscale("log")
    ax.set_xlim(200, 1580 if max(g["T_eff"] for g in G) > 1000 else 980)   # n12 grid reaches 1500 K; v3 stops at 900 K
    ax.set_xlabel("T$_{eff}$ (K)", color=INK)
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.5)
    ax.tick_params(colors=INK, labelsize=7.5)
ax1.set_ylabel("η (mPa·s)", color=INK)
ax2.set_ylabel("D (Å$^2$/ps)", color=INK)
ax1.set_ylim(0.3, 400)
ax2.set_ylim(1e-3, 1)
ax1.text(-0.16, 1.02, "(a)", transform=ax1.transAxes, fontsize=10, fontweight="bold", va="bottom")
ax2.text(-0.16, 1.02, "(b)", transform=ax2.transAxes, fontsize=10, fontweight="bold", va="bottom")

h = [Line2D([], [], marker="o", color=COL["1:1.3"], ms=5.5, ls="", label="urea:AlCl$_3$ = 1:1.3"),
     Line2D([], [], marker="s", color=COL["1:1.5"], ms=5.5, ls="", label="1:1.5"),
     Line2D([], [], marker="o", mfc="white", mec="#555555", mew=1.2, ms=5.5, ls="",
            label="extrapolated (a) / caged or onset (b)" if FIG1_V3 else "extrapolated (a) / sub-diffusive (b)"),
     Line2D([], [], marker="^", mfc="white", mec="#555555", mew=1.2, ms=6, ls="", label="lower bound, η(t$_{max}$)"),
     Line2D([], [], marker="D", mfc=MUTED, mec="white", ms=5, ls="", label="exp. 333 K, Liu et al. [3]" if FIG1_V3 else "exp. 333 K, 1.3 and 1.5 [3]"),
     Line2D([], [], marker="v", mfc=MUTED, mec="white", ms=5, ls="", label="exp. 298 K, Angell et al. [4]" if FIG1_V3 else "exp. 298 K (Angell et al.)"),
     Line2D([], [], marker="P", mfc=MUTED, mec="white", ms=5, ls="", label="exp. 298 K, Sumarlan et al. [5]" if FIG1_V3 else "exp. 298 K (Sumarlan et al.)")]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.2,
           bbox_to_anchor=(0.53, 1.0))
fig.savefig(os.path.join(OUT, "fig2_v2_eta_D.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(OUT, "fig2_v2_eta_D.pdf"), facecolor="white")
print("wrote tables and fig2_v2_eta_D")


# ---------------------------------------------------------------- extras: noise test, Ea(eta), YH, Table 3/4 v2, Fig. 3 v2
from scipy import stats as st

kB = 8.617333e-5
lines = []
# Table 3 v2: per-replica scatter of eta(t_max) vs the Green-Kubo noise estimate
t3 = ["| Comp. | T_nom (K) | n | η(t_max) per replica (mPa·s) | rel. SD observed | rel. SD expected | χ² p | D rel. SD |",
      "|---|---|---|---|---|---|---|---|"]
for g in G:
    if g["n"] < 3:
        continue
    x = np.array(g["eta_rep_obs"])
    rs = x.std(ddof=1) / x.mean()
    exp_rs = R.gk_noise_rel(g["t_max"], g["T_run"])
    chi2 = (g["n"] - 1) * (rs / exp_rs) ** 2
    p = 2 * min(st.chi2.sf(chi2, g["n"] - 1), st.chi2.cdf(chi2, g["n"] - 1))
    Dr = np.array(g["D_rep"]); dsd = Dr.std(ddof=1) / Dr.mean()
    t3.append(f"| {g['comp']} | {g['T_nom']} | {g['n']} | {', '.join(f'{v:.3g}' for v in x)} | {100*rs:.0f}% | "
              f"{100*exp_rs:.0f}% | {p:.3f} | {100*dsd:.0f}% |")
open(os.path.join(OUT, "table3_v2.md"), "w").write("\n".join(t3) + "\n\nExpected per-replica rel. SD = 2√(t_w/3T_run) "
     "(three averaged shear components). χ² p: two-sided test of the observed variance against the expected one.\n")

# apparent activation energies 500-700 K, for eta and D, with SE
def ea_pair(y5, s5, y7, s7, T5, T7, sign):
    dx = 1 / T5 - 1 / T7
    ea = sign * np.log(y5 / y7) / dx * kB * 1e3
    se = np.hypot(s5, s7) / dx * kB * 1e3
    return ea, se
def grp(comp, T):
    return next((g for g in G if g["comp"] == comp and g["T_nom"] == T), None)


COMPS = [c for c in ("1:1.3", "1:1.5") if any(g["comp"] == c for g in G)]
ARR_REPORT = R.CAMPAIGN.get("arrhenius_report", "ols")   # "wls" (v3): Table 4 and Fig. 3 use the weighted fit
ex = {}
for comp in COMPS:
    g5, g7 = grp(comp, 500), grp(comp, 700)
    if g5 is not None and g7 is not None:
        ex[f"Ea_eta_500_700_{comp}"] = ea_pair(g5["eta_inf"], g5["rel_se"], g7["eta_inf"], g7["rel_se"], g5["T_eff"], g7["T_eff"], 1)
        ex[f"Ea_D_500_700_{comp}"] = ea_pair(g7["D"], g7["D_se"] / g7["D"], g5["D"], g5["D_se"] / g5["D"], g5["T_eff"], g7["T_eff"], 1)
    # D: ln(D7/D5)/(1/T5-1/T7)
    gs = [g for g in G if g["comp"] == comp and R.ARR_TMIN is not None and g["T_nom"] >= R.ARR_TMIN]
    if len(gs) >= 3:
        T = np.array([g["T_eff"] for g in gs])
        D = np.array([g["D"] for g in gs]); Dc = D + np.array([g["D_YH_corr"] for g in gs])
        s1 = st.linregress(1 / T, np.log(D)); s2 = st.linregress(1 / T, np.log(Dc))
        ex[f"Ea_D_hiT_{comp}"] = (-s1.slope * kB * 1e3, s1.stderr * kB * 1e3, s1.rvalue ** 2, np.exp(s1.intercept))
        ex[f"Ea_D_hiT_YH_{comp}"] = (-s2.slope * kB * 1e3, s2.stderr * kB * 1e3)
        if ARR_REPORT == "wls":   # v3 (2026-12-21): weighted by the point SEs, as d["arrhenius"]; R² of the OLS fit
            sw = np.array([g["D"] / g["D_se"] for g in gs])          # 1 / (relative SE of D)
            c1 = np.polyfit(1 / T, np.log(D), 1, w=sw); c2 = np.polyfit(1 / T, np.log(Dc), 1, w=sw)
            aw = d["arrhenius"][comp]
            ex[f"Ea_D_hiT_ols_{comp}"] = ex[f"Ea_D_hiT_{comp}"]
            ex[f"Ea_D_hiT_{comp}"] = (-c1[0] * kB * 1e3, aw["Ea_se_meV"], s1.rvalue ** 2, np.exp(c1[1]))
            ex[f"Ea_D_hiT_YH_{comp}"] = (-c2[0] * kB * 1e3, aw["Ea_se_meV"])
    yh = [100 * g["D_YH_corr"] / g["D"] for g in G if g["comp"] == comp and g["T_nom"] >= 700]
    if yh:
        ex[f"YH_range_{comp}"] = (min(yh), max(yh))
# weak-thermostat D (n12 thermostat control only)
if d["thermostat"] is not None:
    Dw = [R.replica_D(R.THERMO_DIR, l)["D"] for l in R.weak_thermo_labels()]
    g7 = grp(R._TC["comp"], R._TC["T"])
    ex["D_weak"] = (float(np.mean(Dw)), float(np.std(Dw, ddof=1) / np.sqrt(len(Dw))))
    ex["D_tight"] = (g7["D"], g7["D_se"])
    ex["D_weak_p"] = float(st.ttest_ind(Dw, g7["D_rep"], equal_var=False).pvalue)
if COMPARE_V1:
    ex["old_firstzero_range"] = (min(v for v in [float(l.split(',')[4]) for l in open(os.path.join(ROOT, 'paper_assets', 'tables', 'table_viscosity_corrected.csv')).read().splitlines()[1:]]),
                                 max(v for v in [float(l.split(',')[4]) for l in open(os.path.join(ROOT, 'paper_assets', 'tables', 'table_viscosity_corrected.csv')).read().splitlines()[1:]]))
json.dump(ex, open(os.path.join(OUT, "extras_v2.json"), "w"), indent=1, default=float)
for k, v in ex.items():
    print(k, np.round(v, 4) if not isinstance(v, float) else round(v, 4))

# Table 4 v2
A = d["arrhenius"]
T_fit = sorted({g["T_nom"] for g in G if R.ARR_TMIN is not None and g["T_nom"] >= R.ARR_TMIN})
FIT_TXT = f"{T_fit[0]}–{T_fit[-1]} K" if T_fit else "not fitted"
t4 = [f"| Composition | Eₐ(D), {FIT_TXT} (meV) | R² | Eₐ(D), 500–700 K (meV) | Eₐ(η), 500–700 K (meV) |", "|---|---|---|---|---|"]
for comp in COMPS:
    a = ex.get(f"Ea_D_hiT_{comp}"); b = ex.get(f"Ea_D_500_700_{comp}"); c = ex.get(f"Ea_eta_500_700_{comp}")
    t4.append(f"| {comp} | {f'{a[0]:.0f} ± {a[1]:.0f}' if a else '–'} | {f'{a[2]:.2f}' if a else '–'} | "
              f"{f'{b[0]:.0f} ± {b[1]:.0f}' if b else '–'} | {f'{c[0]:.0f} ± {c[1]:.0f}' if c else '–'} |")
if ARR_REPORT == "wls":
    t4.append("\nEₐ(D) over the fit range: weighted least squares with the SE of each point (SE inflated by √χ²_red "
              "when χ²_red > 1); R² of the unweighted fit.")
open(os.path.join(OUT, "table4_v2.md"), "w").write("\n".join(t4) + "\n")

# Fig. 3 v2: ln D vs 1000/T with SE and the 900-1500 K fits
fig, ax = plt.subplots(figsize=(85 * MM, 70 * MM))
fig.subplots_adjust(left=0.17, right=0.97, top=0.86, bottom=0.17)
ea_labels = []
for comp in ("1:1.3", "1:1.5"):
    gs = [g for g in G if g["comp"] == comp]
    for g in gs:
        x = 1000 / g["T_eff"]; y = g["D"]; s = g["D_se"]
        lo = y - s if y - s > 0 else y * 0.5
        ax.errorbar(x, y, yerr=[[y - lo], [s]], fmt="none", ecolor=COL[comp], elinewidth=0.9, capsize=2, capthick=0.9, zorder=3)
        ax.plot(x, y, marker=MK[comp], ms=5.5, mfc=COL[comp] if g["regime"] == "diffusive" else "white", mec=COL[comp],
                mew=1.2, ls="", zorder=4)
    a = ex.get(f"Ea_D_hiT_{comp}")
    if a is not None:                     # fit line from 40 K below the lowest to 60 K above the highest fitted T_nom
        T_lo, T_hi = T_fit[0] - 40, T_fit[-1] + 60
        xx = np.linspace(1000 / T_hi, 1000 / T_lo, 50)
        ax.plot(xx, a[3] * np.exp(-a[0] * 1e-3 / kB * xx / 1000), color=COL[comp], lw=1.2, zorder=2)
        ea_labels.append((comp, 1000 / T_lo + 0.03, a[3] * np.exp(-a[0] * 1e-3 / kB / T_lo), f"{a[0]:.0f} ± {a[1]:.0f} meV"))
ys = [y for _, _, y, _ in ea_labels]
if R.CAMPAIGN_NAME != "n12" and len(ys) == 2 and max(ys) / min(ys) < 1.5:   # labels would overlap (v3): list them upper right
    for k, (comp, _, _, txt) in enumerate(ea_labels):
        ax.text(0.97, 0.80 - 0.08 * k, f"{comp}: {txt}", transform=ax.transAxes, color=INK, fontsize=7, ha="right", va="center")
    ax.text(0.97, 0.88, f"Eₐ(D), {TMIN_TXT}", transform=ax.transAxes, color=INK, fontsize=7, ha="right", va="center")
else:                                          # n12 (committed figure kept as is): each label at the low-T end of its fit line
    for comp, x, y, txt in ea_labels:
        ax.text(x, y, txt, color=INK, fontsize=7, va="center")
ax.set_yscale("log")
ax.set_xlabel("1000 K / T$_{eff}$", color=INK)
ax.set_ylabel("D (Å$^2$/ps)", color=INK)
ax.set_xlim(0.55, 3.55)
ax.grid(True, which="major", axis="y", color=GRID, lw=0.5)
ax.tick_params(colors=INK, labelsize=7.5)
h = [Line2D([], [], marker="o", color=COL["1:1.3"], ms=5.5, ls="-", lw=1.2, label="1:1.3"),
     Line2D([], [], marker="s", color=COL["1:1.5"], ms=5.5, ls="-", lw=1.2, label="1:1.5"),
     Line2D([], [], marker="o", mfc="white", mec="#555555", mew=1.2, ms=5.5, ls="", label="sub-diffusive")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.0))
fig.savefig(os.path.join(OUT, "fig3_v2_arrhenius.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(OUT, "fig3_v2_arrhenius.pdf"), facecolor="white")
print("wrote table3_v2, table4_v2, extras, fig3_v2")

# ---------------------------------------------------------------- combined composition test across the grid
def combined(zs, lr, se):
    zs, lr, se = map(np.array, (zs, lr, se))
    w = 1 / se ** 2
    m = np.sum(w * lr) / np.sum(w); s = 1 / np.sqrt(np.sum(w))
    chi = np.sum(w * (lr - m) ** 2)
    return dict(stouffer_z=float(zs.sum() / np.sqrt(len(zs))), stouffer_p=float(2 * st.norm.sf(abs(zs.sum() / np.sqrt(len(zs))))),
                wmean_ratio=float(np.exp(m)), ratio_lo=float(np.exp(m - 1.96 * s)), ratio_hi=float(np.exp(m + 1.96 * s)),
                wmean_p=float(2 * st.norm.sf(abs(m / s))), heterogeneity_p=float(st.chi2.sf(chi, len(zs) - 1)),
                n_positive=int(np.sum(lr > 0)), sign_p=float(st.binomtest(int(np.sum(lr > 0)), len(lr)).pvalue))


def heterogeneity_small_n(pairs, nsim=1000000, seed=20261221):
    """p of Cochran's Q for ln(D 1.5/1.3) across temperatures with the actual replica numbers: Q is compared with its
    distribution over normal replicas simulated at a common ratio and the observed relative SDs (the chi2 reference
    treats the SEs from n = 4 as exact and gives too small a p)."""
    def Q(r, v):                       # r, v: (temperatures, samples)
        w = 1 / v
        m = np.sum(w * r, axis=0) / np.sum(w, axis=0)
        return np.sum(w * (r - m) ** 2, axis=0), m

    def lnratio(a, b):                 # replicas on the last axis
        ma, mb = a.mean(-1), b.mean(-1)
        return np.log(mb / ma), a.var(-1, ddof=1) / a.shape[-1] / ma ** 2 + b.var(-1, ddof=1) / b.shape[-1] / mb ** 2
    obs = np.array([lnratio(a, b) for a, b in pairs])
    q, m = Q(obs[:, 0], obs[:, 1])
    rng = np.random.default_rng(seed)
    hit = done = 0
    while done < nsim:
        k = min(100000, nsim - done)
        sim = np.array([lnratio(1 + a.std(ddof=1) / a.mean() * rng.standard_normal((k, len(a))),
                                np.exp(m) * (1 + b.std(ddof=1) / b.mean() * rng.standard_normal((k, len(b))))) for a, b in pairs])
        hit += int(np.sum(Q(sim[:, 0], sim[:, 1])[0] >= q)); done += k
    return float(hit / nsim)


comb = {}
eta_lr, eta_se, eta_z, eta_T, D_lr, D_se, D_z = [], [], [], [], [], [], []
CC = {c["T_nom"]: c for c in d["composition"]}
for T in R.TEMPS:
    g3, g5 = grp("1:1.3", T), grp("1:1.5", T)
    if g3 is None or g5 is None:
        continue
    if "ratio" in CC[T]:      # eta as chosen in the composition table (eta(t_max) for lower-bound pairs)
        lr = np.log(CC[T]["ratio"]); se = np.hypot(g3["rel_se"], g5["rel_se"])
        eta_lr.append(lr); eta_se.append(se); eta_z.append(lr / se); eta_T.append(T)
    lr = np.log(g5["D"] / g3["D"]); se = np.hypot(g3["D_se"] / g3["D"], g5["D_se"] / g5["D"])
    D_lr.append(lr); D_se.append(se); D_z.append(lr / se)
hi = [i for i, T in enumerate(eta_T) if T >= 500]
comb["eta_1.5_over_1.3"] = combined(eta_z, eta_lr, eta_se)
comb["eta_1.5_over_1.3_T>=500"] = combined([eta_z[i] for i in hi], [eta_lr[i] for i in hi], [eta_se[i] for i in hi])
comb["eta_temperatures"] = eta_T
# sensitivity to the fit weighting: ZOM at b = 1 where both compositions have n >= 8 (300, 500 K)
lr1, se1, per_T_b1 = [], [], {}
for T in R.TEMPS:
    g3, g5 = grp("1:1.3", T), grp("1:1.5", T)
    if g3 is None or g5 is None:
        continue
    se = np.hypot(g3["rel_se"], g5["rel_se"])
    if g3.get("eta_zom_b1") and g5.get("eta_zom_b1"):
        r = g5["eta_zom_b1"] / g3["eta_zom_b1"]
        per_T_b1[T] = dict(ratio=float(r), p=float(2 * st.norm.sf(abs(np.log(r) / se))))
    elif "ratio" in CC[T]:
        r = CC[T]["ratio"]
    else:
        continue
    lr1.append(np.log(r)); se1.append(se)
comb["eta_1.5_over_1.3_b1"] = combined(np.array(lr1) / np.array(se1), lr1, se1)
comb["eta_ratio_b1_per_T"] = per_T_b1
comb["D_1.5_over_1.3"] = combined(D_z, D_lr, D_se)
if R.CAMPAIGN_NAME != "n12":
    comb["D_1.5_over_1.3"]["heterogeneity_p_small_n"] = heterogeneity_small_n(
        [(np.array(grp("1:1.3", T)["D_rep"]), np.array(grp("1:1.5", T)["D_rep"])) for T in R.TEMPS])
json.dump(comb, open(os.path.join(OUT, "composition_combined_v2.json"), "w"), indent=1)
print(json.dumps(comb, indent=1))

# ---------------------------------------------------------------- SM: Table S2 (per replica) and Fig. S3 (running integrals)
def sig3(x):                              # 3 significant figures, fixed notation (no 1.2e+03)
    dec = max(0, 2 - int(np.floor(np.log10(abs(x))))) if x else 0
    return f"{x:.{dec}f}"


if R.CAMPAIGN_NAME != "n12":              # v3 (2026-12-21): no per-replica fitted eta (used nowhere); 3 s.f. throughout
    ts2 = ["| Comp. | T_nom (K) | Run | η(t_max) (mPa·s) | D (Å²/ps) | MSD at end (Å²) |", "|---|---|---|---|---|---|"]
else:
    ts2 = ["| Comp. | T_nom (K) | Run | η(t_max) (mPa·s) | fitted η (mPa·s) | D (Å²/ps) | MSD at end (Å²) |", "|---|---|---|---|---|---|---|"]
for g in G:
    labs = R.SYSTEMS[g["comp"]]["replica_groups"][g["T_nom"]]
    for i, lab in enumerate(labs):
        if R.CAMPAIGN_NAME != "n12":
            ts2.append(f"| {g['comp']} | {g['T_nom']} | {i+1} | {sig3(g['eta_rep_obs'][i])} | {sig3(g['D_rep'][i])} | {g['msd_end'][i]:.1f} |")
        else:
            ts2.append(f"| {g['comp']} | {g['T_nom']} | {i+1} | {g['eta_rep_obs'][i]:.3g} | {g['eta_rep_inf'][i]:.3g} | "
                       f"{g['D_rep'][i]:.4f} | {g['msd_end'][i]:.1f} |")
open(os.path.join(OUT, "tableS2_v2_per_replica.md"), "w").write("\n".join(ts2) + "\n")

NROW = -(-len(G) // 4)                   # 4 panels per row (n12: 16 groups, 4 x 4)
fig, axs = plt.subplots(NROW, 4, figsize=(170 * MM, 190 * MM * NROW / 4), squeeze=False)
fig.subplots_adjust(left=0.07, right=0.985, top=0.95, bottom=0.06, wspace=0.32, hspace=0.42)
for ax in axs.flat[len(G):]:
    ax.set_visible(False)
k = 0
for comp in COMPS:
    s = R.SYSTEMS[comp]; V = s["L"] ** 3
    for T in R.TEMPS:
        g = grp(comp, T)
        if g is None:
            continue
        ax = axs.flat[k]; k += 1
        labs = s["replica_groups"][T]
        reps = [R.replica_eta_running(s["data_dir"], l, V) for l in labs]
        t = reps[0][0]; E = np.array([r[1] for r in reps]); m = E.mean(0)
        sl = slice(None, None, 40)
        for e in E:
            ax.plot(t[sl], e[sl], color="#bdbdbd", lw=0.5)
        ax.plot(t[sl], m[sl], color=COL[comp], lw=1.1)
        z = g["zom"]
        ax.plot(t[sl], R.zom_double(t[sl], z["A"], z["alpha"], z["tau1"], z["tau2"]), color=INK, lw=0.8, ls="--")
        ax.axhline(g["eta_inf"], color=INK, lw=0.5, ls=":")
        ax.set_title(f"{comp}, {T} K ({g['flag']})", fontsize=7, color=INK, pad=3)
        ax.tick_params(labelsize=6, colors=INK)
        ax.set_ylim(bottom=0)
        if k > 4 * (NROW - 1): ax.set_xlabel("t (ps)", fontsize=7)
        if (k - 1) % 4 == 0: ax.set_ylabel("η(t) (mPa·s)", fontsize=7)
fig.savefig(os.path.join(OUT, "figS3_v2_running_integrals.png"), dpi=400, facecolor="white")
print("wrote tableS2_v2_per_replica, figS3_v2_running_integrals")


# ---------------------------------------------------------------- (2026-12-22, cross-model F020) species D, v3 only
if all("D_species" in g for g in G):
    SP = list(R.SPECIES)
    SPN = {"Al": "Al", "Cl": "Cl", "C": "C (urea)"}
    rows = ["Multi-origin D per species, same frames and fit window (lags 1/4–1/2 of the run) as the all-atom D; ± replica SEM.", "",
            "| Comp. | T_nom (K) | n | D all (Å²/ps) | " + " | ".join(f"D {SPN[s]} (Å²/ps)" for s in SP) + " | " +
            " | ".join(f"RMS {SPN[s]} at t_run/2 (Å)" for s in SP) + " |",
            "|---|---|---|---|" + "---|" * (2 * len(SP))]
    for g in G:
        rows.append(f"| {g['comp']} | {g['T_nom']} | {g['n']} | {sig3(g['D'])} ± {sig3(g['D_se'])} | " +
                    " | ".join(f"{sig3(g['D_species'][s]['D'])} ± {sig3(g['D_species'][s]['se'])}" for s in SP) + " | " +
                    " | ".join(f"{np.median(np.sqrt(g['D_species'][s]['msd_end'])):.1f}" for s in SP) + " |")
    rows += ["", "Composition: D(1:1.5)/D(1:1.3) per temperature (Welch p on the replica D).", "",
             "| T_nom (K) | all | " + " | ".join(SPN[s] for s in SP) + " |", "|---|---|" + "---|" * len(SP)]
    spc = {}
    for T in R.TEMPS:
        g3, g5 = grp("1:1.3", T), grp("1:1.5", T)
        if g3 is None or g5 is None:
            continue
        cells = []
        for s in ["all"] + SP:
            a = np.array(g3["D_rep"] if s == "all" else g3["D_species"][s]["rep"])
            b = np.array(g5["D_rep"] if s == "all" else g5["D_species"][s]["rep"])
            r = b.mean() / a.mean(); pw = float(st.ttest_ind(b, a, equal_var=False).pvalue)
            spc.setdefault(s, {})[T] = dict(ratio=float(r), welch_p=pw)
            cells.append(f"{r:.2f} (p {pw:.3f})")
        rows.append(f"| {T} | " + " | ".join(cells) + " |")
    rows += ["", "Across the grid: weighted mean ratio (95% CI) and heterogeneity across temperature (Cochran's Q against its "
             "simulated distribution at the actual replica numbers, as for the all-atom D); Eₐ(D) by weighted least squares "
             f"over T ≥ {R.ARR_TMIN} K (SE inflated by √χ²_red when > 1) and the composition gap.", "",
             "| Species | weighted mean ratio 1.5/1.3 (95% CI) | heterogeneity p | Eₐ 1:1.3 (meV) | Eₐ 1:1.5 (meV) | gap (meV, p) |",
             "|---|---|---|---|---|---|"]
    for s in ["all"] + SP:
        lr, se, z = [], [], []
        pairs = []
        for T in R.TEMPS:
            g3, g5 = grp("1:1.3", T), grp("1:1.5", T)
            if g3 is None or g5 is None:
                continue
            a = np.array(g3["D_rep"] if s == "all" else g3["D_species"][s]["rep"])
            b = np.array(g5["D_rep"] if s == "all" else g5["D_species"][s]["rep"])
            x = np.log(b.mean() / a.mean()); e = np.hypot(a.std(ddof=1) / np.sqrt(len(a)) / a.mean(), b.std(ddof=1) / np.sqrt(len(b)) / b.mean())
            lr.append(x); se.append(e); z.append(x / e); pairs.append((a, b))
        cb = combined(z, lr, se)
        het = heterogeneity_small_n(pairs)
        ea = {}
        for comp in COMPS:
            gs = [g for g in G if g["comp"] == comp and R.ARR_TMIN is not None and g["T_nom"] >= R.ARR_TMIN]
            Dv = [g["D"] if s == "all" else g["D_species"][s]["D"] for g in gs]
            Sv = [g["D_se"] if s == "all" else g["D_species"][s]["se"] for g in gs]
            ea[comp] = R.wls_arrhenius([g["T_eff"] for g in gs], Dv, Sv)
        gap = ea["1:1.5"]["Ea_meV"] - ea["1:1.3"]["Ea_meV"]; gse = np.hypot(ea["1:1.5"]["Ea_se_meV"], ea["1:1.3"]["Ea_se_meV"])
        gp = float(2 * st.norm.sf(abs(gap / gse)))
        spc.setdefault(s, {})["grid"] = dict(cb, heterogeneity_p_small_n=het, Ea=ea, gap_meV=float(gap), gap_se_meV=float(gse), gap_p=gp)
        rows.append(f"| {'all atoms' if s == 'all' else SPN[s]} | {cb['wmean_ratio']:.2f} ({cb['ratio_lo']:.2f}–{cb['ratio_hi']:.2f}) | {het:.4f} | "
                    f"{ea['1:1.3']['Ea_meV']:.0f} ± {ea['1:1.3']['Ea_se_meV']:.0f} | {ea['1:1.5']['Ea_meV']:.0f} ± {ea['1:1.5']['Ea_se_meV']:.0f} | "
                    f"{gap:.0f} ± {gse:.0f} (p {gp:.3f}) |")
    open(os.path.join(OUT, "species_D_v3.md"), "w").write("\n".join(rows) + "\n")
    json.dump(spc, open(os.path.join(OUT, "species_D_v3.json"), "w"), indent=1, default=float)
    print("wrote species_D_v3")

# ---------------------------------------------------------------- (2026-12-22, cross-model F022) fit-start sensitivity
if all("fit_start_scan" in g for g in G) and G[0]["fit_start_scan"]:
    starts = [f["t0_ps"] for f in G[0]["fit_start_scan"]]
    rows = ["ZOM fit (b = 1/2) of the replica-mean running integral from later fit starts. Reported: start 10 fs. "
            "Each cell: η_inf (mPa·s), change from the reported fit, t_max/τ₂, class (* τ₂ at its upper bound 5 t_max).", "",
            "| Comp. | T_nom (K) | reported | " + " | ".join(f"start {t0:g} ps" for t0 in starts) + " |",
            "|---|---|---|" + "---|" * len(starts)]
    CL = {"plateau": "plateau", "extrapolated": "extrap.", "lower bound": "LB"}
    nchg = {t0: 0 for t0 in starts}
    for g in G:
        k = nd_for(g["eta_inf"])
        cells = [f"{fmt(g['eta_inf'], k)}, {g['t_over_tau']:.1f}, {CL[g['flag']]}"]
        for f in g["fit_start_scan"]:
            pin = "*" if f["pinned"] else ""
            cells.append(f"{fmt(f['eta_inf'], k)} ({100*(f['eta_inf']/g['eta_inf']-1):+.0f}%), {f['t_over_tau']:.1f}{pin}, {CL[f['flag']]}")
            nchg[f["t0_ps"]] += f["flag"] != g["flag"]
        rows.append(f"| {g['comp']} | {g['T_nom']} | " + " | ".join(cells) + " |")
    rows += ["", "Class changes against the reported fit: " + "; ".join(f"start {t0:g} ps: {nchg[t0]} of {len(G)}" for t0 in starts) + "."]
    open(os.path.join(OUT, "fitstart_v3.md"), "w").write("\n".join(rows) + "\n")
    print("wrote fitstart_v3")

