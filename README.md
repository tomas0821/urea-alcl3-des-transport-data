# Data and code: viscosity and diffusion of urea–AlCl₃ deep eutectic solvents from a machine-learned interatomic potential

José Javier Arce Solórzano, Andrés Díaz Pereira and Tomas Rojas.

This repository holds the data and scripts behind the article *Viscosity and diffusion of urea–AlCl₃ deep eutectic
solvents from a machine-learned interatomic potential* (submitted to the *Journal of Molecular Liquids*, 2026).
It covers the DeepMD potential and its training data, the held-out DFT test, the inputs and outputs of all 80
production runs (AlCl₃/urea molar ratios 1.3 and 1.5, 300–900 K) and of the twelve 1.3 runs at 500 K extended
to 1 ns, and the analysis that produces the article's tables and figures. Contact: tomas.rojas_s@ucr.ac.cr.

## Contents

| Folder | Content | Size |
|---|---|---|
| `potential/production/model_0…3` | The four-model DeepMD committee. `model_0` drives all MD; models 1–3 give the committee deviation. | 104 MB |
| `potential/control_no_aimd/model_0…3` | Four control models trained in the same way without the six AIMD sets. | 103 MB |
| `training_data/` | 235 DeePMD systems (npy), 27,928 labeled frames: `aimd/` (six AIMD sets, 5,118 frames) and `dpgen/iter.NNNNNN/data.SSS` (active-learning labels of iterations 0–38, 22,810 frames). | 639 MB |
| `dpgen/` | DP-GEN settings: `param_stage1.json` (iterations 0–33), `param_stage2.json` (iterations 34–38), `machine.json`. | 80 kB |
| `heldout_dft/` | The 60 held-out DFT configurations with stress: Quantum ESPRESSO inputs and outputs (`qe/`), the same data in DeePMD format (`npy/`), the comparison with each committee model (`stress_check_model*.md/.json`) and the scripts. | 4 MB |
| `aimd/inputs/` | Initial cells (Packmol inputs and packed structures) and Quantum ESPRESSO AIMD inputs. | 0.1 MB |
| `md/inputs/` | LAMMPS inputs and job scripts of the anneals and production runs. | 0.1 MB |
| `md/anneal/<comp>/a1…a3/` | The three 900 K anneals per composition: thermo log and configurations every 2.5 ps. The production runs start from these anneals at 40–70 ps. | 8 MB |
| `md/production/<comp>/T<T>/r<NN>/` | The 80 production runs (see below). | 1.9 GB |
| `md/extension_1ns/1-1.3/T500/r<NN>/` | The twelve 1:1.3 runs at 500 K extended from 125 ps to 1 ns (Supplementary Material, Section S5; see below). | 581 MB |
| `analysis/` | The analysis pipeline, and in `results/` its outputs as reported in the article. `figures/`: the scripts of main-text Figs. 2–4 and their outputs. `extension_1ns/`: the analysis of the 1 ns runs and, in `results/`, its outputs. | 17 MB |
| `checks/` | Scripts and summaries of the checks in the article and its Supplementary Material: timestep test, density at 1 bar (with and without D3), D3 virial and DFT cutoff checks, stationarity, Al speciation, committee deviation and parity figures. | 2 MB |

`<comp>` is `1-1.3` or `1-1.5` (urea:AlCl₃ = 1:1.3 and 1:1.5, i.e. AlCl₃/urea molar ratios 1.3 and 1.5).

### Files of each production run

| File | Content |
|---|---|
| `run.json` | Metadata: seed, starting state, ramp, equilibration and production lengths, timestep, thermostat, md5 of the potential, job IDs. |
| `equil.log` | LAMMPS log of the 25 ps ramp from 900 K and the 50 ps equilibration. |
| `log.lammps` | LAMMPS log of the production. |
| `shear_corr.dat` | Shear-stress autocorrelation, LAMMPS `fix ave/correlate` format: columns index, lag (steps), number of samples, ⟨PxyPxy⟩, ⟨PxzPxz⟩, ⟨PyzPyz⟩ (bar²); a running average written in blocks, the last of which covers the whole run. For the 300 K runs (two 125 ps pieces) it is computed from the joined stress series by `md/inputs/merge_pieces.py`, in the same format. |
| `shear_pressures.dat` | Shear-stress series Pxy, Pxz, Pyz (bar). |
| `msd.dat` | All-atom mean-square displacement (Å²) from the production start. |
| `dump.lammpstrj` | Configurations every 2.5 ps (id, type, x, y, z). |

The runs in `md/extension_1ns/` continue the 500 K runs of `md/production/1-1.3/T500/` with seven more 125 ps pieces
(`md/inputs/submit_chain.sh` with `PROD_PS_EXT=1000`, read by `chain_params.py`), joined by `merge_pieces.py`; their first
125 ps are the production run of the same name, whose `equil.log` applies. `shear_corr.dat` is computed over the joined
stress series (every 0.25 fs) with a 125 ps window; the longer windows use `shear_pressures.dat` (every 2.5 fs).

## Reproducing the tables and figures

Requires Python 3.9 or later with numpy, scipy and matplotlib.

```
cd analysis
./make_all.sh          # about 20 min on 8 cores; writes results_rerun/
```

`make_all.sh` runs `run_discovery.py` (lists the runs), `reanalysis_eta_v2.py` (Green–Kubo η, D and their
uncertainties) and `reanalysis_v2_outputs.py` (Tables 2–4 and S6, Figs. 5 and S4, the composition tests). The
choices it makes (fit windows, decay models, exclusions) are set in `runs_config.json`. Compare `results_rerun/`
with `results/`: all tables, JSON files and PNG figures are reproduced byte for byte (the PDF figures differ only
in their embedded dates). `firstzero_pressure.py` and `subsample_4run.py` write the remaining two result files.

The other scripts in `analysis/` ran in the original project layout, where the runs sat in `production_v3/`. To run
`speciation_census_v3.py` or `urea_integrity_v3.py` here, first link the data: `ln -s ../md/production analysis/production_v3`.
`analysis/extra/` holds the scripts of SM Tables S7 and S8 and of the displacement over the D fit window.

### The 1 ns extension

```
cd analysis/extension_1ns
./make_all.sh --cache  # about 6 h on 12 cores; about 12 h without --cache
```

It writes `results_rerun/`, to compare with `results/` (the JSON files, logs and `fig_S5.png` are reproduced byte for
byte): η for windows of 25–300 ps, the full pipeline at a 250 ps window, D over segments of the runs, the local MSD
slope, and Fig. S5 with the per-segment η of its caption. Most of
the time is the replica bootstrap. `--cache` reuses the 250 ps bootstrap shipped in `results/ra_out_250/` (keyed by
a hash of its input, so only if the data give the same running integrals); `final_eta.py` always recomputes its
bootstrap, because its five windows share one cache entry.

### Figures of the article

| Figure | Script | File |
|---|---|---|
| Fig. 1 | `heldout_dft/plot_stress_parity.py` | `checks/parity_figures/figS_stress_parity_heldout.png` |
| Figs. 2–4 | `analysis/figures/make_figures.py` (Fig. 2 composes the OVITO renders of `render_structure.py`, which needs OVITO 3) | `analysis/figures/fig_structure.png`, `fig_msd.png`, `fig_gk.png` |
| Fig. 5 | `analysis/reanalysis_v2_outputs.py` | `analysis/results/fig2_v2_eta_D.png` |
| Figs. S1, S2 | `checks/parity_figures/plot_parity.py` | `checks/parity_figures/figS1_parity_energy_prod.png`, `figS2_parity_force_prod.png` |
| Fig. S4 | `analysis/reanalysis_v2_outputs.py` | `analysis/results/figS3_v2_running_integrals.png` |
| Fig. S5 | `analysis/extension_1ns/fig_S5.py` | `analysis/extension_1ns/results/fig_S5.png` |

## Notes

- Production MD used the compressed form of `potential/production/model_0/model.pb` (made with `dp compress`; its md5,
  `787a404e…`, is in every `run.json`). The compressed files (280 MB each) exceed GitHub's file size limit, so only
  the frozen models are here; `compress.json` records the compression settings.
- The paths in the models' `input.json` and in `run.json` are those on the cluster where the work ran.
  `training_data/systems.txt` lists the training systems in the order of `input.json`, with their paths in this
  repository.
- Not included, available from the corresponding author: the per-atom committee-deviation files (2.8 GB),
  binary restart files, and the raw trajectories of the checks.

## Units and conventions

- LAMMPS metal units; timestep 0.025 fs; Nosé–Hoover NVT with 0.1 ps damping.
- Atom types: Al Cl C H N O in the production and anneal cells; Al C Cl H N O in the training data and the models'
  type map (LAMMPS maps them by name through `pair_coeff`).

## Software

- DFT: Quantum ESPRESSO 7.3.1 (AIMD) and 7.5 (active-learning labels and held-out configurations).
- Potential: DeePMD-kit 3.0.1 (training) and DP-GEN 0.13.3.
- MD: LAMMPS 22 Jul 2025 (Update 6) with DeePMD-kit 3.2.0.

## Versions

- 1.1 (2026-12-31): adds the twelve 1:1.3 runs at 500 K extended to 1 ns and their analysis (`md/extension_1ns/`,
  `analysis/extension_1ns/`), the scripts of main-text Figs. 2–4 (`analysis/figures/`) and the `PROD_PS_EXT` option of
  `md/inputs/chain_params.py`. The files of version 1.0 are otherwise unchanged.
- 1.0 (2026-12-22): first release.

## License

Data: Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`). Code (`*.py`, `*.sh`): MIT (`LICENSE`).

## Funding

This work was supported by the Vicerrectoría de Investigación of the Universidad de Costa Rica through project
Pry01-136-2026.

## How to cite

Please cite the article and this dataset (Zenodo DOI on the repository page). `CITATION.cff` has the dataset entry.
