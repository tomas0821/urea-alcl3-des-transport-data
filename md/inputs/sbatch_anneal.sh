#!/bin/bash
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --time=23:00:00   # QOS gpu MaxWall is 1 day; anneal ~13 h
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --job-name=v3_anneal
#SBATCH --array=0-5
#SBATCH --output=anneal_%A_%a.out
# Stage 4a: three independent 900 K anneals per composition (start: the three 700 K end states of the n = 12
# campaign). NOT SUBMITTED: needs the stage-2b models and the user's OK.  --no-requeue: a requeued LAMMPS run
# would restart from t = 0 and append to the same files (the DP-GEN iteration-36 failure of 2026-12-09).
#   cd ~/Lammps/production_v3 && sbatch scripts/sbatch_anneal.sh
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3
ANNEAL_PS=${ANNEAL_PS:-100}; TANN=${TANN:-900}
COMPS=(1-1.3 1-1.3 1-1.3 1-1.5 1-1.5 1-1.5); SRC=("" _r2 _r3 "" _r2 _r3)
i=$SLURM_ARRAY_TASK_ID; c=${COMPS[$i]}; k=$((i % 3 + 1))
W=$P/$c/anneal/a$k; mkdir -p $W; cd $W
[ -e anneal_final.bin ] && { echo "ABORT: $W already annealed"; exit 2; }
start=$L/urea_AlCl3_$c/restart_after_gpu_T700${SRC[$i]}.bin
for m in 0 1 2 3; do [ -s $M/model_$m/graph-compress.pb ] || { echo "ABORT: missing model_$m"; exit 2; }; done
echo "anneal $c a$k from $start  $(date)"
srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $P/scripts/anneal.in -log log.lammps -screen none \
  -var start $start -var Tann $TANN -var seed $((7310 + 97 * i)) -var tdamp 0.1 \
  -var nsteps $((ANNEAL_PS * 40000)) \
  -var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb \
  -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb
echo "done $(date)"
