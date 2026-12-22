#!/bin/bash
#SBATCH --job-name=prod05
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --no-requeue
#SBATCH --output=logs/prod05_%A_%a.out
# 0.5 fs production check (2026-12-21): 900 K, replicas r01-r04 of both compositions, 125 ps NVT each from the
# same equilibrated state as the 0.025 fs production run (production_v3/<comp>/T900/rNN/equil/equil_final.bin).
# Tree layout for run_discovery: prod05/<comp>/T900/rNN/ with run.json (status complete only on success).
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3; B=$L/timestep_test
CASES=("1-1.3 01" "1-1.3 02" "1-1.3 03" "1-1.3 04" "1-1.5 01" "1-1.5 02" "1-1.5 03" "1-1.5 04")
read -r comp rep <<< "${CASES[$SLURM_ARRAY_TASK_ID]}"; T=900
start=$P/$comp/T$T/r$rep/equil/equil_final.bin
[ -s "$start" ] || { echo "ABORT: missing $start"; exit 2; }
W=$B/prod05/$comp/T$T/r$rep; [ -e $W/log.lammps ] && { echo "ABORT: $W has a run; move it aside first"; exit 2; }
mkdir -p $W; cd $W
md5=$(md5sum $M/model_0/graph-compress.pb | cut -c1-32)
natoms=$(python3 -c "import json;print(json.load(open('$P/$comp/T$T/r$rep/run.json'))['natoms'])")
wr () { python3 - "$@" <<'PY'
import json, sys
d = json.load(open("run.json")) if len(sys.argv) > 1 and sys.argv[1] == "--update" else {}
for kv in sys.argv[2 if d else 1:]:
    k, v = kv.split("=", 1)
    try: v = json.loads(v)
    except ValueError: pass
    d[k] = v
json.dump(d, open("run.json", "w"), indent=1)
PY
}
wr comp=$comp T=$T replica=$((10#$rep)) start_state=$start prod_ps=125 pieces=1 corr_window_ps=25 natoms=$natoms \
   dt_fs=0.5 tdamp_ps=0.1 model_md5=$md5 job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} \
   sacf_source='"ave/correlate every step (0.5 fs), 25 ps window"' status=running
echo "$comp T$T r$rep dt 0.5 fs, 125 ps from $start; $(date)"
srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $B/prod05.in -log log.lammps -screen none \
  -var start $start -var T $T \
  -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb \
  -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb \
  && { wr --update status=complete; echo "status: complete $(date)"; } \
  || { wr --update status=failed; echo "status: FAILED $(date)"; tail -5 log.lammps; exit 1; }
