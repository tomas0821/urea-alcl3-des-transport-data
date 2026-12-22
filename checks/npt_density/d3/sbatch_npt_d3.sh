#!/bin/bash
#SBATCH --job-name=nptd3
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/nptd3_%A_%a.out
# F018 follow-up (2026-12-21): production potential + D3(BJ) at 1 bar, 300 K, 0.5 fs, 50 ps, 4 MPI ranks (7.2 steps/s in
# timing job 153430). Array 0 = 1:1.3, 1 = 1:1.5, from the production r01 end states.
set -uo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3; B=$L/npt_density/d3
case $SLURM_ARRAY_TASK_ID in 0) c=1-1.3;; 1) c=1-1.5;; *) echo "ABORT: bad task"; exit 2;; esac
start=$P/$c/T300/r01/p2/restart_final.bin; W=$B/runs/$c/T300
[ -s "$start" ] || { echo "ABORT: missing $start"; exit 2; }
[ -e $W/log.lammps ] && { echo "ABORT: $W has a run; move it aside first"; exit 2; }
mkdir -p $W; cd $W; echo "$c 300 K D3 NPT 1 bar from $start; $(date)" | tee run.txt
if srun --mpi=pmix --ntasks=4 --cpus-per-task=1 --gres=gpu:a100_1g.10gb:1 lmp -in $B/npt_d3.in -log log.lammps -screen none \
  -var start $start -var T 300 -var dt_ps 0.0005 -var steps 100000 -var every 200 -var dump_every 5000 -var rc 20 -var cnc 15 \
  -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb; then
  if grep -q "Fix halt condition" log.lammps; then s=expanded; else s=complete; fi; echo "status: $s $(date)" | tee status.txt
else echo "status: FAILED $(date)" | tee status.txt; tail -5 log.lammps; exit 1; fi
