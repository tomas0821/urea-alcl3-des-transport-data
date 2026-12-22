#!/bin/bash
#SBATCH --partition=gpu-mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --time=23:00:00   # overridden by submit_chain.sh: MIG equil 16 h / piece 23 h, A100 equil 9 h / piece 14 h
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
# Stage 4b chain job (2026-12-11). One replica = one equilibration job + N production pieces of PIECE_PS.
# Submitted by submit_chain.sh only (it sets partition, GPU type and time limit). Env from submit_chain.sh:
#   TASK = 0-based line in tasks.txt; STAGE = equil | prod; PIECE = 1..N (prod); GPU_GRES; CHAIN_AUTO = 1 to
#   submit the next stage of this replica when this one ends normally (submit_chain.sh --from-job).
# Durations: ramp 25 ps + equil 50 ps; production 125 ps (one piece), 300 K 250 ps (two pieces, 62.5 ps window).
# --no-requeue: a requeued LAMMPS run would restart and append to the same files (DP-GEN iteration 36, 2026-12-09).
set -euo pipefail
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh
conda activate /home/tomas.rojas_s/deepmd-kit/envs/deepmd-gpu-lmp
L=/home/tomas.rojas_s/Lammps; P=$L/production_v3; M=$L/dpgen/production_model_v3; S=$P/scripts
: "${TASK:?TASK not set}" "${STAGE:?STAGE not set}" "${GPU_GRES:?GPU_GRES not set}"; CHAIN_AUTO=${CHAIN_AUTO:-0}
read -r comp T rep snap seed < <(sed -n "$((TASK + 1))p" $P/tasks.txt)
eval "$(python3 $S/chain_params.py $T)"      # sets PROD_PS PIECE_PS NPIECES CORR_NREP CORR_NFREQ RAMP_PS EQUIL_PS TANN
W=$P/$comp/T$T/r$rep; mkdir -p $W/equil; cd $W
MV="-var m0 $M/model_0/graph-compress.pb -var m1 $M/model_1/graph-compress.pb -var m2 $M/model_2/graph-compress.pb -var m3 $M/model_3/graph-compress.pb"
setjson () { python3 $S/runjson.py run.json "$@"; }
echo "$STAGE ${PIECE:-} $comp T$T r$rep job $SLURM_JOB_ID $(date)"
if [ "$STAGE" = equil ]; then
  [ -e equil/equil_final.bin ] && { echo "ABORT: $W already equilibrated"; exit 2; }
  [ -e equil/equil.log ] && { echo "ABORT: $W has a partial equilibration; move it aside first"; exit 2; }
  md5=$(md5sum $M/model_0/graph-compress.pb | cut -c1-32)
  natoms=$(awk '/^ITEM: NUMBER OF ATOMS/{getline; print; exit}' $(dirname $snap)/anneal.lammpstrj)
  setjson --init comp=$comp T=$T replica=$((10#$rep)) seed=$seed start_state=$snap ramp_ps=$RAMP_PS equil_ps=$EQUIL_PS \
    prod_ps=$PROD_PS piece_ps=$PIECE_PS pieces=$NPIECES corr_window_ps=$(awk -v n=$CORR_NREP 'BEGIN{print n*10*0.025e-3}') \
    natoms=$natoms dt_fs=0.025 tdamp_ps=0.1 tann_K=$TANN model_md5=$md5 job_equil=$SLURM_JOB_ID status=equil_running
  srun --ntasks=1 --cpus-per-task=4 --gres=$GPU_GRES lmp -in $S/equil.in -log equil/equil.log -screen none \
    -var snap $snap -var T $T -var Tann $TANN -var seed $seed -var tdamp 0.1 \
    -var ramp_steps $((RAMP_PS * 40000)) -var equil_steps $((EQUIL_PS * 40000)) $MV \
    && setjson status=equil_done || { setjson status=equil_failed; exit 1; }
elif [ "$STAGE" = prod ]; then
  : "${PIECE:?PIECE not set}"
  [ "$PIECE" -le "$NPIECES" ] || { echo "ABORT: piece $PIECE > $NPIECES"; exit 2; }
  if [ "$PIECE" -eq 1 ]; then start=$W/equil/equil_final.bin; else start=$W/p$((PIECE - 1))/restart_final.bin; fi
  [ -s "$start" ] || { echo "ABORT: missing $start"; setjson status=p${PIECE}_failed note="missing start file"; exit 2; }
  [ -e p$PIECE/log.lammps ] && { echo "ABORT: $W/p$PIECE has a partial run; move it aside first"; exit 2; }
  mkdir -p p$PIECE
  setjson status=p${PIECE}_running job_p$PIECE=$SLURM_JOB_ID
  srun --ntasks=1 --cpus-per-task=4 --gres=$GPU_GRES lmp -in $S/prod_piece.in -log p$PIECE/log.lammps -screen none \
    -var start $start -var piece $PIECE -var T $T -var tdamp 0.1 -var piece_steps $((PIECE_PS * 40000)) \
    -var corr_nrep $CORR_NREP -var corr_nfreq $CORR_NFREQ $MV \
    && setjson status=p${PIECE}_done || { setjson status=p${PIECE}_failed; exit 1; }
  if [ "$PIECE" -eq "$NPIECES" ]; then
    python3 $S/merge_pieces.py $W && echo "merged: $(python3 -c 'import json;print(json.load(open("run.json"))["status"])')"
  fi
else
  echo "ABORT: STAGE must be equil or prod"; exit 2
fi
echo "done $(date)"
if [ "$CHAIN_AUTO" = 1 ]; then
  $S/submit_chain.sh --from-job $TASK && setjson next_submit=ok || { setjson next_submit=failed; echo "next stage NOT submitted"; }
fi
