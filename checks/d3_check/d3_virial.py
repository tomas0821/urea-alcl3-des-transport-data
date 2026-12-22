#!/usr/bin/env python3
"""F017 (cold round 2026-12-20): size of the D3(BJ) dispersion term on the 60 held-out DFT configurations
(potential_validation/stress_check/heldout_npy, 5 frames x 12 sets, unit cells). PBE parameters of simple-dftd3
(Grimme D3 with Becke-Johnson damping), with and without the three-body ATM term. Reports, per set, the D3
pressure, the D3 shear stress relative to the SD of the DFT shear stress (the metric of Table S2), and the D3
forces relative to the DFT forces. Sign of the D3 virial fixed by a finite-difference check on one frame.
Run with ~/.venvs/dftd3/bin/python (simple-dftd3 1.7.0). Usage: d3_virial.py NPYDIR OUTPREFIX"""
import glob, json, os, sys
import numpy as np
from dftd3.interface import DispersionModel, RationalDampingParam

BOHR = 0.529177210903            # Å
HA = 27.211386245988             # eV
EV_A3_TO_KBAR = 1602.1766
Z = {"Al": 13, "C": 6, "Cl": 17, "H": 1, "N": 7, "O": 8}
npy, outp = sys.argv[1], sys.argv[2]


def d3(numbers, pos, cell, atm=True):
    m = DispersionModel(numbers, pos / BOHR, cell / BOHR, periodic=np.array([True] * 3))
    p = RationalDampingParam(method="pbe", atm=atm)
    r = m.get_dispersion(p, grad=True)
    return r["energy"] * HA, -np.asarray(r["gradient"]) * HA / BOHR, np.asarray(r["virial"]) * HA   # eV, eV/Å, eV


# finite-difference sign check of the virial on the first frame of the first set
first = sorted(glob.glob(os.path.join(npy, "*")))[0]
tm = open(os.path.join(first, "type_map.raw")).read().split(); ty = np.loadtxt(os.path.join(first, "type.raw"), dtype=int)
nums = np.array([Z[tm[t]] for t in ty])
c0 = np.load(glob.glob(os.path.join(first, "set.*", "coord.npy"))[0])[0].reshape(-1, 3)
b0 = np.load(glob.glob(os.path.join(first, "set.*", "box.npy"))[0])[0].reshape(3, 3)
V0 = abs(np.linalg.det(b0)); h = 1e-4
Ep = d3(nums, c0 * (1 + h), b0 * (1 + h))[0]; Em = d3(nums, c0 * (1 - h), b0 * (1 - h))[0]
P_fd = -(Ep - Em) / (V0 * ((1 + h) ** 3 - (1 - h) ** 3))        # eV/Å^3
vir0 = d3(nums, c0, b0)[2]
P_vir = np.trace(vir0) / (3 * V0)
sign = 1.0 if np.sign(P_vir) == np.sign(P_fd) else -1.0
check = dict(P_fd_kbar=P_fd * EV_A3_TO_KBAR, P_from_virial_kbar=sign * P_vir * EV_A3_TO_KBAR, virial_sign=sign)
print("sign check:", check)

rows = []
for d in sorted(glob.glob(os.path.join(npy, "*"))):
    tag = os.path.basename(d)
    tm = open(os.path.join(d, "type_map.raw")).read().split(); ty = np.loadtxt(os.path.join(d, "type.raw"), dtype=int)
    nums = np.array([Z[tm[t]] for t in ty])
    S = sorted(glob.glob(os.path.join(d, "set.*")))
    C = np.vstack([np.load(os.path.join(s, "coord.npy")) for s in S]); B = np.vstack([np.load(os.path.join(s, "box.npy")) for s in S])
    Vd = np.vstack([np.load(os.path.join(s, "virial.npy")) for s in S]); Fd = np.vstack([np.load(os.path.join(s, "force.npy")) for s in S])
    out = {"atm": [], "2b": []}
    for i in range(len(C)):
        cell = B[i].reshape(3, 3); V = abs(np.linalg.det(cell)); pos = C[i].reshape(-1, 3)
        for key, atm in (("atm", True), ("2b", False)):
            e, f, vir = d3(nums, pos, cell, atm)
            s = sign * vir / V * EV_A3_TO_KBAR                       # same convention as the DeePMD virial / V
            out[key].append(dict(e=e / len(nums), s=s, f=f, sdft=Vd[i].reshape(3, 3) / V * EV_A3_TO_KBAR, fdft=Fd[i].reshape(-1, 3)))
    r = dict(set=tag, frames=len(C))
    for key in ("atm", "2b"):
        o = out[key]
        off = lambda m: np.array([m[0, 1], m[0, 2], m[1, 2]])
        sh_d3 = np.concatenate([off(x["s"]) for x in o]); sh_dft = np.concatenate([off(x["sdft"]) for x in o])
        p_d3 = np.array([np.trace(x["s"]) / 3 for x in o]); p_dft = np.array([np.trace(x["sdft"]) / 3 for x in o])
        f_d3 = np.concatenate([x["f"].ravel() for x in o]); f_dft = np.concatenate([x["fdft"].ravel() for x in o])
        k = float(np.sum((sh_dft + sh_d3) * sh_dft) / np.sum(sh_dft ** 2))       # slope through the origin
        r[key] = dict(P_d3_kbar=float(p_d3.mean()), P_d3_sd_kbar=float(p_d3.std(ddof=1)), P_dft_config_kbar=float(p_dft.mean()),
                      shear_d3_rms_kbar=float(np.sqrt(np.mean(sh_d3 ** 2))), shear_dft_sd_kbar=float(sh_dft.std()),
                      shear_d3_rms_over_dft_sd=float(np.sqrt(np.mean(sh_d3 ** 2)) / sh_dft.std()),
                      shear_slope_dft_plus_d3_vs_dft=k, shear_var_ratio=float(np.var(sh_dft + sh_d3) / np.var(sh_dft)),
                      f_d3_rms=float(np.sqrt(np.mean(f_d3 ** 2))), f_dft_rms=float(np.sqrt(np.mean(f_dft ** 2))),
                      e_d3_meV_atom=float(1000 * np.mean([x["e"] for x in o])), e_d3_sd_meV_atom=float(1000 * np.std([x["e"] for x in o], ddof=1)))
    rows.append(r)
    a = r["atm"]
    print(f"{tag:12s} P_D3 {a['P_d3_kbar']:+6.2f} kbar (DFT config {a['P_dft_config_kbar']:5.1f}) | shear D3 rms {a['shear_d3_rms_kbar']:.3f} kbar "
          f"= {100*a['shear_d3_rms_over_dft_sd']:4.1f}% of DFT SD | slope {a['shear_slope_dft_plus_d3_vs_dft']:.3f} var ratio {a['shear_var_ratio']:.3f} | "
          f"F_D3 rms {a['f_d3_rms']:.3f} vs DFT {a['f_dft_rms']:.2f} eV/A | E_D3 {a['e_d3_meV_atom']:.0f} +- {a['e_d3_sd_meV_atom']:.2f} meV/atom")
json.dump(dict(sign_check=check, sets=rows, method="simple-dftd3 1.7.0, RationalDampingParam(method='pbe'), atm True/False"),
          open(outp + ".json", "w"), indent=1)
L = ["| Set | P_D3 (kbar) | DFT configurational P (kbar) | D3 shear RMS (kbar) | % of DFT shear SD | shear slope (DFT+D3 vs DFT) | D3 force RMS (eV/Å) |",
     "|---|---|---|---|---|---|---|"]
for r in rows:
    a = r["atm"]
    L.append(f"| {r['set']} | {a['P_d3_kbar']:+.2f} | {a['P_dft_config_kbar']:.1f} | {a['shear_d3_rms_kbar']:.3f} | {100*a['shear_d3_rms_over_dft_sd']:.1f}% | "
             f"{a['shear_slope_dft_plus_d3_vs_dft']:.3f} | {a['f_d3_rms']:.3f} |")
for key in ("atm", "2b"):
    P = [r[key]["P_d3_kbar"] for r in rows]; S = [100 * r[key]["shear_d3_rms_over_dft_sd"] for r in rows]
    K = [r[key]["shear_slope_dft_plus_d3_vs_dft"] for r in rows]; Vr = [r[key]["shear_var_ratio"] for r in rows]
    L.append(f"\n{key}: P_D3 {min(P):+.2f} to {max(P):+.2f} kbar; D3 shear RMS {min(S):.1f}-{max(S):.1f}% of the DFT shear SD; "
             f"slope {min(K):.3f}-{max(K):.3f}; shear variance ratio {min(Vr):.3f}-{max(Vr):.3f}")
L.append(f"\nSign check (finite difference on {os.path.basename(first)} frame 0): {check}")
open(outp + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L[-3:]))
