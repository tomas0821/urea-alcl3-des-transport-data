# F012 timestep test, 2026-12-21

Array 153392 (gpu-mig, 8 tasks, 16-33 min each, ~3.5 MIG-slice-h in all). From the end state of production
replica r01 (0.025 fs) of 1:1.3 and 1:1.5 at 300 and 900 K: 20 ps Nose-Hoover NVT (Tdamp 0.1 ps, as production),
then 20 ps NVE, at dt = 0.25 and 0.5 fs. Inputs ts_test.in, sbatch_ts_test.sh; raw data runs/; analysis
ts_analyze.py (ts_test.md/.json), ts_noise_msd.py, ts_noise_allrep.py (noise yardsticks from the production runs).

## Static properties, committee deviation, energy conservation (ts_test.md)
- NVE energy drift: |drift| <= 0.0002 meV/atom/ps, <= 0.003 meV/atom over 20 ps; RMS fluctuation 0.003-0.007
  (0.25 fs) and 0.007-0.019 meV/atom (0.5 fs). NVE mean T 296-316 K (300 K) and 889-899 K (900 K), flat within each
  leg (first vs last 5 ps within 5 K); the offset is set by the instantaneous T at the switch (e.g. 319 K -> 316 K).
- Potential energy vs the last 20 ps of production: -0.39 to +0.86 meV/atom; SD of 20 ps window means in
  production 0.31-0.50 meV/atom. No ordering by dt.
- Pressure: -0.70 to +0.69 kbar (window SD 0.22-0.27 kbar); signs mixed, |dP| larger at 0.25 than at 0.5 fs.
- Shear-stress SD (0.1 ps sampling) / production: NVT legs 0.97-1.11, NVE legs 0.97-1.07; mean 1.008 (0.25 fs),
  1.013 (0.5 fs); 20 ps window SD in production at the same sampling 2.4-3.3%.
- Committee max force deviation, mean / max: 0.097-0.159 / 0.13-0.32 eV/A vs production 0.098-0.158 / 0.17-0.38.

## Diffusion (MSD, NVT+NVE legs, 40 ps, frames every 2.5 ps; ratio to the pooled 40 ps windows of all production
replicas at that T: 12 replicas at 300 K, 4 with local dumps at 900 K)
| | 1:1.3 0.25 fs | 1:1.3 0.5 fs | 1:1.5 0.25 fs | 1:1.5 0.5 fs | window SD |
|---|---|---|---|---|---|
| 300 K, MSD(10 ps) | 0.83 | 0.96 | 0.98 | 1.03 | 9-11% |
| 900 K, MSD(10 ps) | 0.89 | 0.99 | 0.99 | 0.91 | 4% |
| 900 K, MSD(20 ps) | 0.88 | 0.95 | 0.96 | 0.89 | 5-6% |

Two of the four 900 K runs lie 2.5-3 SD low; the low ones are 0.25 fs at 1:1.3 and 0.5 fs at 1:1.5, so the
deviation is not ordered by dt (an integration error would grow as dt^2). Not settled by 40 ps runs.

## 0.5 fs production check at 900 K (array 153404, 8 x 125 ps, 52-54 min each on a MIG slice)
r01-r04 of both compositions, each from the same equil_final.bin as the 0.025 fs replica. prod05_compare.md,
prod05_static.md (Welch, n = 4 + 4).
- P: -0.05 +- 0.14 and +0.04 +- 0.05 kbar; shear-stress SD +0.1% and -0.5%; PE +0.5 +- 0.2 and +0.2 +- 0.2 meV/atom;
  T +1.0 and +2.1 K; mean max force deviation +0.9% and +0.5%.
- D(0.5)/D(0.025): 1.03 +- 0.06 (1:1.3), 0.89 +- 0.07 (1:1.5); pooled 0.958, 95% CI 0.86-1.06, p = 0.39.
- eta fit 2.06 vs 2.05 (1:1.3) and 1.70 vs 1.79 mPa s (1:1.5); each group carries ~26% noise, so this is a weak test.
- D(1:1.5)/D(1:1.3) at 900 K: 0.99 at 0.5 fs against 1.14 at 0.025 fs.

## Verdict
At 900 K 0.5 fs reproduces the static properties, and D within the error (a reduction larger than 14% is excluded).
In the 20 ps tests the pressure (up to 0.7 kbar, about 3 window SD) and the shear SD (up to +11%, window SD 3%) went
beyond the production window scatter in single runs; the 125 ps runs do not show either shift. Not tested: 0.5 fs
beyond 40 ps at 300-600 K.
