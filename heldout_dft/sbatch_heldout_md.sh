#!/bin/bash
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --job-name=heldout_md
#SBATCH --array=0-1
#SBATCH --output=heldout_md_%A_%a.out
# Step 1 of the stress check: 12 short unit-cell runs (2 compositions x 300/500/600/700/800/900 K). NOT SUBMITTED.
# 2026-12-13: two array tasks (one per composition) running their six temperatures one after another, so the
# stress check holds 2 QOS gpu slots instead of 12 (MaxSubmitPU 20 is shared with other GPU-QOS jobs).
#   mkdir -p ~/Lammps/stress_check && cp heldout_md.in sbatch_heldout_md.sh make_qe_inputs.py sbatch_qe_stress.sh ~/Lammps/stress_check/
#   cd ~/Lammps/stress_check && sbatch sbatch_heldout_md.sh
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; S=$L/stress_check; M=$L/dpgen/production_model_v3/model_0/graph-compress.pb
COMPS=(1-1.3 1-1.3 1-1.3 1-1.3 1-1.3 1-1.3 1-1.5 1-1.5 1-1.5 1-1.5 1-1.5 1-1.5)
TS=(300 500 600 700 800 900 300 500 600 700 800 900)
SRC=(300 500 500 700 700 900 300 500 500 700 700 900)     # stage-1 run whose end state starts this one
for i in $(seq $((SLURM_ARRAY_TASK_ID * 6)) $((SLURM_ARRAY_TASK_ID * 6 + 5))); do
  c=${COMPS[$i]}; T=${TS[$i]}
  W=$S/md/${c}_T$T; mkdir -p $W; cd $W
  if grep -q "Total wall time" log.lammps 2>/dev/null; then echo "skip $W (done)"; continue; fi
  [ -e log.lammps ] && { echo "ABORT: $W has a partial run; move it aside first"; exit 2; }
  srun --ntasks=1 --cpus-per-task=4 --gres=gpu:a100_1g.10gb:1 lmp -in $S/heldout_md.in -log log.lammps -screen none -var T $T -var seed $((5501 + 13 * i)) \
    -var start $L/dpgen_cold3/stage1_longmd/${c}_T${SRC[$i]}/final.bin -var m0 $M
  echo "done $c $T $(date)"
done
