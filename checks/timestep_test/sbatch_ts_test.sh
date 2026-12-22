#!/bin/bash
#SBATCH --job-name=ts_test
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --no-requeue
#SBATCH --output=logs/ts_%A_%a.out
# F012 timestep test (2026-12-21): 2 compositions x 300/900 K x dt 0.25/0.5 fs, each 20 ps NVT + 20 ps NVE from
# the end of production replica r01. Expected ~25-50 min per task on a MIG slice (production: ~70 steps/s).
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3; B=$L/timestep_test
CASES=("1-1.3 300 0.25" "1-1.3 300 0.5" "1-1.3 900 0.25" "1-1.3 900 0.5" "1-1.5 300 0.25" "1-1.5 300 0.5" "1-1.5 900 0.25" "1-1.5 900 0.5")
read -r comp T dtfs <<< "${CASES[$SLURM_ARRAY_TASK_ID]}"
if [ "$T" = 300 ]; then start=$P/$comp/T300/r01/p2/restart_final.bin; else start=$P/$comp/T$T/r01/p1/restart_final.bin; fi
[ -s "$start" ] || { echo "ABORT: missing $start"; exit 2; }
W=$B/$comp/T${T}_dt${dtfs}; [ -e $W/log.lammps ] && { echo "ABORT: $W has a run; move it aside first"; exit 2; }
mkdir -p $W; cd $W
dt_ps=$(awk -v d=$dtfs 'BEGIN{printf "%.6f", d/1000}')
nsteps=$(awk -v d=$dtfs 'BEGIN{printf "%d", 20000/d}')          # 20 ps
every=$(awk -v d=$dtfs 'BEGIN{printf "%d", 100/d}')             # 0.1 ps
dumpev=$(awk -v d=$dtfs 'BEGIN{printf "%d", 2500/d}')           # 2.5 ps
md5=$(md5sum $M/model_0/graph-compress.pb | cut -c1-32)
printf '{"comp": "%s", "T": %s, "dt_fs": %s, "start": "%s", "nvt_ps": 20, "nve_ps": 20, "tdamp_ps": 0.1, "model_md5": "%s", "job": "%s_%s"}\n' \
  $comp $T $dtfs $start $md5 $SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID > run.json
echo "$comp T$T dt $dtfs fs: $nsteps + $nsteps steps, devi/thermo every $every, dump every $dumpev; $(date)"
srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $B/ts_test.in -log log.lammps -screen none \
  -var start $start -var T $T -var dt_ps $dt_ps -var nvt_steps $nsteps -var nve_steps $nsteps \
  -var devi_every $every -var thermo_every $every -var dump_every $dumpev \
  -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb \
  -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb \
  && echo "status: complete $(date)" || { echo "status: FAILED $(date)"; tail -5 log.lammps; exit 1; }
