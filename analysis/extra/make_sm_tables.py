"""SM Tables S7 (fit start) and S8 (species D) from reanalysis_v3/reanalysis_v2.json (pipeline run 2026-12-22)."""
import json, math, os
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'reanalysis_v2.json')))
G = d["groups"]
CL = {"plateau": "plateau", "extrapolated": "extrap.", "lower bound": "LB"}
def fe(x): return f"{x:.0f}" if x >= 20 else (f"{x:.1f}" if x >= 2 else f"{x:.2f}")
t7 = ["| Comp. | T_nom (K) | start 10 fs (reported) | start 0.1 ps | start 0.5 ps | start 1 ps |", "|---|---|---|---|---|---|"]
for g in G:
    cells = [f"{fe(g['eta_inf'])}, {g['t_over_tau']:.1f}, {CL[g['flag']]}"]
    for f in g["fit_start_scan"]:
        ch = round(100 * (f['eta_inf'] / g['eta_inf'] - 1))
        cells.append(f"{fe(f['eta_inf'])} ({'+' if ch > 0 else ''}{ch}%), {f['t_over_tau']:.1f}{'*' if f['pinned'] else ''}, {CL[f['flag']]}")
    t7.append(f"| {g['comp']} | {g['T_nom']} | " + " | ".join(cells) + " |")
def pm(x, se):
    dec = -int(math.floor(math.log10(se)))
    return f"{x:.{dec}f} ± {se:.{dec}f}"
t8 = ["| Comp. | T_nom (K) | n | D Al (Å²/ps) | D Cl (Å²/ps) | D C, urea (Å²/ps) |", "|---|---|---|---|---|---|"]
for g in G:
    t8.append(f"| {g['comp']} | {g['T_nom']} | {g['n']} | " + " | ".join(pm(g['D_species'][s]['D'], g['D_species'][s]['se']) for s in ("Al", "Cl", "C")) + " |")
open("tableS7_fitstart.md", "w").write("\n".join(t7) + "\n")
open("tableS8_species_D.md", "w").write("\n".join(t8) + "\n")
print("\n".join(t7)); print(); print("\n".join(t8))
