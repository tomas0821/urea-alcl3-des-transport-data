#!/bin/bash
# Fill free QOS gpu slots with the next unstarted stage-4b chains, in the order of fill_order.txt (2026-12-14).
# fill_order.txt: tasks.txt indices, round-robin over the 12 (composition, T) by replica number (r02 of all, r03 ...).
# Run by hand (from the session, after a waiter reports a free slot); never from cron or a job. The user's standing OK
# (2026-12-14) covers filling slots with these chains. submit_chain.sh still enforces MaxSubmitPU with 2 spare slots.
#   fill_slots.sh [--dry-run] [MAX]   (MAX = at most this many new chains, default: all free slots)
set -euo pipefail
P=${P:-/home/tomas.rojas_s/Lammps/production_v3}; S=$P/scripts; MAXSUB=20; HEADROOM=2
dry=""; max=999
for a in "$@"; do case $a in --dry-run) dry=--dry-run;; *) max=$a;; esac; done
used=$(squeue -u $USER -h -q gpu | wc -l); free=$((MAXSUB - HEADROOM - used)); [ $free -lt $max ] || free=$max
[ $free -gt 0 ] || { echo "no free slot (QOS gpu jobs now: $used)"; exit 0; }
queued=$(squeue -u $USER -h -o "%j")
pick=()
for i in $(cat $P/fill_order.txt); do
  read -r comp T rep snap seed < <(sed -n "$((i + 1))p" $P/tasks.txt)
  W=$P/$comp/T$T/r$rep
  [ -e $W/equil ] && continue                                   # started (or finished) already
  echo "$queued" | grep -q "^v3_${comp}_T${T}_r${rep}_" && continue
  pick+=($i); [ ${#pick[@]} -ge $free ] && break
done
[ ${#pick[@]} -gt 0 ] || { echo "all chains started"; exit 0; }
echo "free slots: $free; next chains: ${pick[*]}"
$S/submit_chain.sh $dry "${pick[@]}"
