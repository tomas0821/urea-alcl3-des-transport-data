#!/bin/bash
# Submit the next stage of stage-4b replica chains (2026-12-11). A replica = equil -> p1 [-> p2]. This script
# submits ONE job per replica, its next unfinished stage (found from the files), on a MIG slice or, if one is idle
# and nobody else waits for partition gpu, a full A100 (pick_gpu.py). With auto-continue (default) each job, when
# it ends normally, calls this script again (--from-job) to submit its own next stage, so a chain holds one QOS
# slot at a time and the 20-job MaxSubmitPU limit allows up to ~18 chains in flight. Never changes account/QOS.
#   submit_chain.sh [--no-continue] [--mig-only] [--dry-run] IDX [IDX ...]   (IDX = 0-based line in tasks.txt)
#   --no-continue : submit the next stage only, no auto-continuation (the gate wave: equilibrations only)
#   --from-job    : internal, used by sbatch_piece.sh at the end of a stage
#   --a100        : manual moves only: force a full A100 (when pick_gpu misses a free one, e.g. a pending a100 job
#                   that Slurm planned on the other node); never used from a job (2026-12-16)
# Each new wave needs the user's OK; the auto-continuation of an approved chain is part of that OK.
set -euo pipefail
P=${P:-/home/tomas.rojas_s/Lammps/production_v3}; S=${S:-$P/scripts}; MAXSUB=20; HEADROOM=2
auto=1; dry=0; fromjob=0; migonly=""; force=""; idx=()
for a in "$@"; do case $a in --no-continue) auto=0;; --dry-run) dry=1;; --from-job) fromjob=1;; --mig-only) migonly=--mig-only;; --a100) force=a100;;
  -*) echo "unknown option $a"; exit 2;; *) idx+=("$a");; esac; done
[ ${#idx[@]} -gt 0 ] || { sed -n 2,10p "$0"; exit 2; }
mkdir -p $P/slurm
next_stage () {  # echoes "equil", "prod K", "done" or "busy <reason>"
  local W=$1 n=$2
  if [ ! -s $W/equil/equil_final.bin ]; then
    [ -e $W/equil/equil.log ] && { echo "busy equil started or partial"; return; }
    echo equil; return
  fi
  for k in $(seq 1 $n); do
    [ -s $W/p$k/restart_final.bin ] && continue
    [ -e $W/p$k/log.lammps ] && { echo "busy p$k started or partial"; return; }
    echo "prod $k"; return
  done
  echo done
}
plan=(); tm=0; ta=0
queued_names=$(squeue -u $USER -h -o "%i %j" 2>/dev/null || true)
for i in "${idx[@]}"; do
  read -r comp T rep snap seed < <(sed -n "$((i + 1))p" $P/tasks.txt)
  [ -n "${comp:-}" ] || { echo "ABORT: no line $((i + 1)) in tasks.txt"; exit 2; }
  eval "$(python3 $S/chain_params.py $T)"
  W=$P/$comp/T$T/r$rep; tag=${comp}_T${T}_r${rep}
  if echo "$queued_names" | awk -v me="${SLURM_JOB_ID:-x}" '$1 != me {print $2}' | grep -q "^v3_${tag}_"; then
    echo "$tag: skip, a job for this replica is already queued"; continue; fi
  ns=$(next_stage $W $NPIECES)
  case $ns in done|busy*) echo "$tag: skip ($ns)"; continue;; esac
  if [ -n "$force" ] && [ $fromjob = 0 ]; then kind=$force; else [ "$ns" = equil ] && hrs=7 || hrs=11.5; kind=$(python3 $S/pick_gpu.py --taken-mig $tm --taken-a100 $ta --hours $hrs $migonly); fi
  [ $kind = a100 ] && ta=$((ta + 1)) || tm=$((tm + 1))
  plan+=("$i $tag $kind $ns")
done
[ ${#plan[@]} -gt 0 ] || { echo "nothing to submit"; exit 0; }
used=$(squeue -u $USER -h -q gpu | wc -l)
if [ $fromjob = 1 ]; then free=$((MAXSUB - used)); else free=$((MAXSUB - HEADROOM - used)); fi
echo "jobs to submit: ${#plan[@]}; QOS gpu jobs now: $used; allowed now: $free"
[ ${#plan[@]} -le $free ] || { echo "ABORT: would exceed MaxSubmitPU ($MAXSUB, headroom $HEADROOM for continuations)"; exit 3; }
for line in "${plan[@]}"; do
  read -r i tag kind stage piece <<< "$line"
  if [ $kind = a100 ]; then part=gpu; gres=gpu:a100:1; [ $stage = equil ] && tl=07:00:00 || tl=11:30:00   # equil 5.5-5.7 h, piece 9.2-9.5 h measured; short limits fit the backfill window on cngpu002 (2026-12-14/15)
  else part=gpu-mig; gres=gpu:a100_1g.10gb:1; [ $stage = equil ] && tl=16:00:00 || tl=23:00:00; fi
  name=v3_${tag}_${stage}${piece:-}
  cmd=(sbatch --parsable --partition=$part --gres=$gres --time=$tl --job-name=$name --output=$P/slurm/${name}_%j.out
       --export=ALL,TASK=$i,STAGE=$stage,PIECE=${piece:-0},GPU_GRES=$gres,CHAIN_AUTO=$auto $S/sbatch_piece.sh)
  if [ $dry = 1 ]; then echo "  [dry] ${cmd[*]}"; continue; fi
  jid=""
  for try in 1 2 3 4 5 6 7 8 9 10; do
    jid=$("${cmd[@]}" 2>$P/slurm/.sbatch_err) && break
    jid=""; [ $fromjob = 1 ] || break; sleep 60     # from a job: wait for a QOS slot to free up
  done
  [ -n "$jid" ] || { echo "$tag: SUBMIT FAILED: $(cat $P/slurm/.sbatch_err)"; exit 4; }
  echo "$(date '+%F %T') $name $jid $kind auto=$auto ${SLURM_JOB_ID:+from-job=$SLURM_JOB_ID}" >> $P/submissions.log
  echo "$tag: $stage${piece:-} -> $jid ($kind, $tl)"
done
