#!/bin/bash
#SBATCH --job-name=qe_cutoff
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=qe_cutoff_%j.out
# F017, second part (2026-12-21): plane-wave convergence of the DFT stress on two held-out frames. Inputs are the
# stress_check inputs (47/330 Ry, conv_thr 1e-6; their outputs are the baseline) with only ecutwfc, ecutrho and
# conv_thr changed. e47_r564: density cutoff alone; e47_r330_tight: SCF threshold alone. 2 x 16 ranks at a time.
set -uo pipefail
L=/home/tomas.rojas_s/Lammps; Q=$L/stress_check/qe; W=$L/cutoff_check; cd $W
module purge; module load gnu15 openmpi5 qe/7.5-cpu
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU; export OMP_NUM_THREADS=1
FRAMES="1-1.3_T300_t25.0ps 1-1.5_T900_t25.0ps"
CASES="e47_r330_tight:47:330:1e-09 e47_r564:47:564:1e-06 e60_r480:60:480:1e-06 e80_r640:80:640:1e-06 e100_r800:100:800:1e-06"
running=0
for c in $CASES; do IFS=: read -r name ew er ct <<< "$c"
  for f in $FRAMES; do
    d=$W/qe/$f/$name; mkdir -p $d
    grep -q "JOB DONE" $d/output 2>/dev/null && continue
    sed -e "s/^ecutwfc=.*/ecutwfc=$ew,/" -e "s/^ecutrho=.*/ecutrho=$er,/" -e "s/^conv_thr=.*/conv_thr=$ct,/" $Q/$f/input > $d/input
    ( cd $d && srun --mpi=pmix --exact -n 16 -c 1 --mem=30G /opt/ohpc/pub/apps/qe-7.5-cpu/bin/pw.x -npool 1 -in input > output 2>err ) &
    running=$((running + 1))
    if [ $running -ge 2 ]; then wait -n; running=$((running - 1)); fi
  done
done
wait
echo "QE: $(grep -l 'JOB DONE' $W/qe/*/*/output | wc -l) of 10 done; $(date)"
grep -H "WALL" $W/qe/*/*/output | grep PWSCF
