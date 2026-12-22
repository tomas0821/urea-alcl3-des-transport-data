#!/usr/bin/env python3
"""Compare the stage-2b potential with DFT on the held-out frames: energy, forces and stress (Limitation 2).
The shear components matter for Green-Kubo: if predicted shear stress = k x DFT shear stress, the GK viscosity
scales by about k^2, so the pooled slope k (least squares through the origin) and k^2 are reported.
Inputs (copied from the cluster): DPTEST/heldout_<tag>.{e_peratom,f,v}.out from sbatch_dptest.sh and
NPY/<tag>/set.*/box.npy from sbatch_qe_stress.sh. Usage: compare_stress.py DPTEST NPY [--out stress_check.md]"""
import argparse, glob, json, os
import numpy as np
EV_A3_TO_GPA = 160.21766
ap = argparse.ArgumentParser(); ap.add_argument("dptest"); ap.add_argument("npy"); ap.add_argument("--out", default="stress_check.md")
a = ap.parse_args()
rows, pooled = {}, {}
for vf in sorted(glob.glob(os.path.join(a.dptest, "heldout_*.v.out"))):
    tag = os.path.basename(vf)[len("heldout_"):-len(".v.out")].replace("p", ".")  # files: heldout_1-1p3_T300 (2026-12-14)
    comp = tag.split("_T")[0]; T = int(tag.split("_T")[1])
    v = np.atleast_2d(np.loadtxt(vf)); e = np.atleast_2d(np.loadtxt(vf.replace(".v.out", ".e_peratom.out")))
    f = np.loadtxt(vf.replace(".v.out", ".f.out"))
    box = np.vstack([np.load(b) for b in sorted(glob.glob(os.path.join(a.npy, tag, "set.*", "box.npy")))])
    vol = np.abs(np.linalg.det(box.reshape(-1, 3, 3)))
    s_dft, s_dp = v[:, :9] / vol[:, None] * EV_A3_TO_GPA, v[:, 9:] / vol[:, None] * EV_A3_TO_GPA
    off = [1, 2, 5]                                     # xy, xz, yz
    p_dft, p_dp = s_dft[:, [0, 4, 8]].mean(1), s_dp[:, [0, 4, 8]].mean(1)
    r = dict(comp=comp, T=T, frames=len(v),
             e_rmse_meV=1000 * float(np.sqrt(np.mean((e[:, 0] - e[:, 1]) ** 2))),
             e_offset_meV=1000 * float(np.mean(e[:, 1] - e[:, 0])),
             f_rmse=float(np.sqrt(np.mean((f[:, :3] - f[:, 3:]) ** 2))),
             shear_rmse_GPa=float(np.sqrt(np.mean((s_dft[:, off] - s_dp[:, off]) ** 2))),
             shear_sd_dft_GPa=float(np.std(s_dft[:, off])),
             pressure_mean_dft_GPa=float(p_dft.mean()), pressure_mean_dp_GPa=float(p_dp.mean()))
    rows[tag] = r
    pc = pooled.setdefault(comp, [[], []]); pc[0].extend(s_dft[:, off].ravel()); pc[1].extend(s_dp[:, off].ravel())
L = ["| set | frames | E RMSE (meV/atom) | E offset | F RMSE (eV/Å) | shear RMSE (GPa) | DFT shear SD (GPa) | P DFT / DP (GPa) |",
     "|---|---|---|---|---|---|---|---|"]
for tag, r in rows.items():
    L.append(f"| {tag} | {r['frames']} | {r['e_rmse_meV']:.2f} | {r['e_offset_meV']:+.2f} | {r['f_rmse']:.3f} | {r['shear_rmse_GPa']:.3f} | "
             f"{r['shear_sd_dft_GPa']:.3f} | {r['pressure_mean_dft_GPa']:.2f} / {r['pressure_mean_dp_GPa']:.2f} |")
L += ["", "| composition | shear values | slope k (DP vs DFT, through origin) | R² | implied η factor k² |", "|---|---|---|---|---|"]
summ = {}
for comp, (x, y) in pooled.items():
    x, y = np.array(x), np.array(y); k = float(x @ y / (x @ x)); r2 = float(1 - np.sum((y - k * x) ** 2) / np.sum((y - y.mean()) ** 2))
    summ[comp] = dict(n=len(x), slope=k, r2=r2, eta_factor=k * k)
    L.append(f"| {comp} | {len(x)} | {k:.3f} | {r2:.3f} | {k*k:.2f} |")
open(a.out, "w").write("\n".join(L) + "\n"); json.dump(dict(sets=rows, pooled=summ), open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
print("\n".join(L))
