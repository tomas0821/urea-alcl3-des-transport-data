# F018: density at 1 bar, 2026-12-21

Arrays 153417 (0.5 fs) and 153418 (0.025 fs control), ~1.6 MIG-slice-h. Inputs npt.in, sbatch_npt.sh; analysis
npt_analyze.py (npt_density.md), npt_d3.py (npt_d3_*.txt/json).

**The production potential has no bound liquid at 1 bar.** Lowering the pressure from the production value to 1 bar in
10 ps, all four cells (1:1.3 and 1:1.5, 300 and 600 K) passed twice their volume after 11-14 ps and were stopped. Along
the expansion the pressure stayed positive down to about 1.0 g/cm3 and the potential energy fell (-14 to -17 meV/atom
at half density), so nothing holds the liquid together. All urea stayed intact. The committee force deviation is normal
down to about 1.3 g/cm3 and 2-2.7 times the production mean below 1.1 g/cm3 (outside the fixed-volume training data).

Control: it fell back to 1:1.3 300 K but started from the end of the expanded run, so it does not test whether the
timestep affects the onset. It kept expanding at 0.025 fs (0.80 -> 0.61 g/cm3 in 10 ps).

D3(BJ) added afterwards to the 300 K frames (sampled without D3; pressure during a ramp, not an equilibrium density):
- 1-1.3: zero pressure at 1.554 g/cm3 (pairwise D3), 1.528 with +0.57 kbar for the three-body term; -3.3% and -4.9% against the fixed density 1.607
- 1-1.5: zero pressure at 1.573 g/cm3 (pairwise D3), 1.547 with +0.57 kbar for the three-body term; -3.2% and -4.8% against the fixed density 1.625
With D3 the energy rises on expansion (+20 meV/atom at half density), i.e. cohesion returns.

## D3 during the run (2026-12-21; arrays 153433, 153434; npt_d3_analyze.py, npt_d3_density.md)

LAMMPS dispersion/d3 (BJ, PBE, two-body, 20/15 A) on top of the potential, 300 K, 1 bar, 0.5 fs, 50 ps from the production
r01 end states. The liquid stays bound (no cavity above 4 A, total PE rises as it expands, committee deviation at production
level, all urea intact), but the density had not levelled off: 1.503 (1:1.3) and 1.469 g/cm3 (1:1.5) over the last 5 ps,
6.5% and 9.6% below experiment, and falling 0.6% and 1.6% per 10 ps over the last 25 ps. So the 1-bar density of
potential + D3 is at most these values. Timestep control: the dispersion-free 10 ps ramp at 0.025 fs follows the 0.5 fs
density within 2% (no systematic sign).
