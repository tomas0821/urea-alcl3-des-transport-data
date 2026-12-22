#!/usr/bin/env python3
"""Write QE single-point inputs (forces + stress) for the held-out frames: dump frames at >= --min-ps
(default 15 ps, i.e. frames 6-10 of 0..10) of every md/<comp>_T<T>/heldout.lammpstrj.
DFT settings are those of the DP-GEN labels (iteration-36 fp input), except tstress = .true.
Type ids 1-6 = Al C Cl H N O (stage-1 restarts). Run inside the QE job (it only writes text files).
Usage: make_qe_inputs.py ROOT [--min-ps 15]"""
import argparse, glob, os
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--min-ps", type=float, default=15.0)
a = ap.parse_args()
EL = ["Al", "C", "Cl", "H", "N", "O"]
MASS = [26.982, 12.011, 35.453, 1.008, 14.007, 15.999]
PP = ["Al.pbe-n-kjpaw_psl.1.0.0.UPF", "C.pbe-n-kjpaw_psl.1.0.0.UPF", "Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
      "H.pbe-kjpaw_psl.1.0.0.UPF", "N.pbe-n-kjpaw_psl.1.0.0.UPF", "O.pbe-n-kjpaw_psl.1.0.0.UPF"]
HEAD = """&control
calculation='scf',
outdir='./tmp/',
tprnfor=.TRUE.,
tstress=.TRUE.,
etot_conv_thr=1e-06,
forc_conv_thr=0.0,
disk_io='none',
pseudo_dir='/home/tomas.rojas_s/pseudo',
/
&system
ecutwfc=47.0,
ecutrho=330.0,
occupations='smearing',
smearing='mp',
degauss=0.02,
nosym=.TRUE.,
ibrav=0,
nat={nat},
ntyp=6,
/
&electrons
conv_thr=1e-06,
mixing_beta=0.4,
electron_maxstep=200,
/
"""
n = 0
for dump in sorted(glob.glob(os.path.join(a.root, "md", "*", "heldout.lammpstrj"))):
    tag = os.path.basename(os.path.dirname(dump))
    with open(dump) as f:
        L = f.read().splitlines()
    i = 0
    while i < len(L):
        step = int(L[i + 1]); nat = int(L[i + 3]); bounds = [L[i + 5 + k].split() for k in range(3)]
        box = [float(b[1]) - float(b[0]) for b in bounds]; lo = [float(b[0]) for b in bounds]
        atoms = sorted((l.split() for l in L[i + 9:i + 9 + nat]), key=lambda r: int(r[0]))
        i += 9 + nat
        t_ps = step * 0.025e-3
        if t_ps < a.min_ps - 1e-9:
            continue
        d = os.path.join(a.root, "qe", f"{tag}_t{t_ps:04.1f}ps"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "input"), "w") as g:
            g.write(HEAD.format(nat=nat))
            g.write("\nATOMIC_SPECIES\n" + "".join(f"{e} {m} {p}\n" for e, m, p in zip(EL, MASS, PP)))
            g.write("\nCELL_PARAMETERS { angstrom }\n" + "".join(" ".join(f"{(box[r] if c == r else 0.0):.6f}" for c in range(3)) + "\n" for r in range(3)))
            g.write("\nATOMIC_POSITIONS { angstrom }\n")
            for r in atoms:
                x = [float(r[2 + k]) - lo[k] for k in range(3)]
                g.write(f"{EL[int(r[1]) - 1]} {x[0]:.8f} {x[1]:.8f} {x[2]:.8f}\n")
            g.write("\nK_POINTS gamma\n")
        n += 1
print(f"{n} QE inputs under {os.path.join(a.root, 'qe')}")
