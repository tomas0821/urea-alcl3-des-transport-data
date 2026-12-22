#!/bin/bash
#SBATCH --job-name=d3time
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=d3_timing2_%j.out
set -uo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; M=$L/dpgen/production_model_v3; B=$L/npt_density/d3
start=$L/production_v3/1-1.3/T300/r01/p2/restart_final.bin
MV="-var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb"
for c in "d3only_30 none yes 1 30 20" "plain_30_np1 none no 1 30 20" "epair_30_np1 epair no 1 30 20" "ppair_30_np1 ppair no 1 30 20" "plain_30_np4 none no 4 30 20" "plain_20_np4 none no 4 20 15"; do
  read -r name extra d3only np rc cnc <<< "$c"; rm -rf $B/timing2/$name; mkdir -p $B/timing2/$name; cd $B/timing2/$name
  echo "== $name"; timeout 900 srun --ntasks=$np --cpus-per-task=1 --gres=gpu:a100_1g.10gb:1 lmp -in $B/d3_timing2.in -log log.lammps -screen none \
    -var start $start -var extra $extra -var d3only $d3only -var rc $rc -var cnc $cnc $MV; echo "exit $?"
  grep -A3 "^ *Step" log.lammps | head -4; grep "Performance" log.lammps | tail -1; grep "(1) pair\|(2) pair\|cut " log.lammps | head -4; grep "^ERROR" log.lammps | head -2 | cut -c1-200
done
