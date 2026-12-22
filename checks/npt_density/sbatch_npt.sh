#!/bin/bash
#SBATCH --job-name=npt1bar
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/npt_%A_%a.out
# F018 (2026-12-21). Array 0-3: 0.5 fs, 10 ps ramp to 1 bar + hold (300 K: 100 ps in all, 600 K: 50 ps).
# Task 4 (control, submitted with --dependency on 0-3): 10 ps at 1 bar and 0.025 fs from the end of 1:1.3 600 K,
# or of 1:1.3 300 K if the 600 K run expanded or failed.
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3; B=$L/npt_density
dt=0.0005; ramp=20000; every=200; dumpev=5000
case $SLURM_ARRAY_TASK_ID in
  0) W=$B/1-1.3/T300; T=300; start=$P/1-1.3/T300/r01/p2/restart_final.bin; p0=10600; hold=180000;;
  1) W=$B/1-1.5/T300; T=300; start=$P/1-1.5/T300/r01/p2/restart_final.bin; p0=10700; hold=180000;;
  2) W=$B/1-1.3/T600; T=600; start=$P/1-1.3/T600/r01/p1/restart_final.bin; p0=15300; hold=80000;;
  3) W=$B/1-1.5/T600; T=600; start=$P/1-1.5/T600/r01/p1/restart_final.bin; p0=15400; hold=80000;;
  4) T=600; grep -q "status: complete" $B/1-1.3/T600/status.txt 2>/dev/null || T=300
     start=$B/1-1.3/T$T/restart_final.bin; W=$B/1-1.3/T${T}_dt0.025; dt=0.000025; ramp=0; p0=1; hold=400000; every=4000; dumpev=100000;;
  *) echo "ABORT: bad task"; exit 2;;
esac
[ -s "$start" ] || { echo "ABORT: missing $start"; exit 2; }
[ -e $W/log.lammps ] && { echo "ABORT: $W has a run; move it aside first"; exit 2; }
mkdir -p $W; cd $W
echo "$W T $T dt $dt ps, ramp $ramp hold $hold from $start; $(date)" | tee run.txt
if srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $B/npt.in -log log.lammps -screen none \
  -var start $start -var T $T -var dt_ps $dt -var pstart $p0 -var ramp_steps $ramp -var hold_steps $hold \
  -var every $every -var dump_every $dumpev -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb \
  -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb; then
  if grep -q "Fix halt condition" log.lammps; then s=expanded; else s=complete; fi
  echo "status: $s $(date)" | tee status.txt
else echo "status: FAILED $(date)" | tee status.txt; tail -5 log.lammps; exit 1; fi
