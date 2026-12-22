#!/bin/bash
#SBATCH --job-name=d3time
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=d3_timing_%j.out
# Timing of DeepMD + D3 (2026-12-21): no D3; D3 30/20 A (simple-dftd3 default reach) on 1 and 4 MPI ranks; D3 20/15 A.
set -uo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; M=$L/dpgen/production_model_v3; B=$L/npt_density/d3
start=$L/production_v3/1-1.3/T300/r01/p2/restart_final.bin
MV="-var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb"
for c in "nod3 no 1 30 20" "d3_20_np4 yes 4 20 15" "d3_30_np4 yes 4 30 20" "d3_30_np1 yes 1 30 20"; do
  read -r name d3 np rc cnc <<< "$c"; rm -rf $B/timing/$name; mkdir -p $B/timing/$name; cd $B/timing/$name
  echo "== $name"; timeout 1200 srun --ntasks=$np --cpus-per-task=1 --gres=gpu:a100_1g.10gb:1 lmp -in $B/d3_timing.in -log log.lammps -screen none \
    -var start $start -var d3 $d3 -var rc $rc -var cnc $cnc $MV; echo "exit $?"
  grep -A7 "^ *Step" log.lammps | head -8; grep "Loop time\|Performance" log.lammps | tail -2; grep -i "error" log.lammps | head -3
done
