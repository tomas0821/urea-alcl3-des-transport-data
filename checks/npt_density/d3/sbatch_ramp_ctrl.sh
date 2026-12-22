#!/bin/bash
#SBATCH --job-name=rampctl
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/rampctl_%j.out
# Timestep control for the NPT runs (2026-12-21): the 10 ps ramp to 1 bar of array 153417 task 0 (1:1.3, 300 K, no D3,
# 0.5 fs), repeated at 0.025 fs from the same start, then 1 ps at 1 bar. Compare V(t) with npt_density/1-1.3/T300.
set -uo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; M=$L/dpgen/production_model_v3; B=$L/npt_density
start=$L/production_v3/1-1.3/T300/r01/p2/restart_final.bin; W=$B/1-1.3/T300_ramp_dt0.025
[ -e $W/log.lammps ] && { echo "ABORT: $W has a run"; exit 2; }
mkdir -p $W; cd $W; echo "ramp control 0.025 fs from $start; $(date)" | tee run.txt
if srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $B/npt.in -log log.lammps -screen none \
  -var start $start -var T 300 -var dt_ps 0.000025 -var pstart 10600 -var ramp_steps 400000 -var hold_steps 40000 \
  -var every 4000 -var dump_every 100000 -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb \
  -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb; then
  if grep -q "Fix halt condition" log.lammps; then s=expanded; else s=complete; fi; echo "status: $s $(date)" | tee status.txt
else echo "status: FAILED $(date)" | tee status.txt; tail -5 log.lammps; exit 1; fi
