#!/bin/bash
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --job-name=qe_stress
#SBATCH --output=qe_stress_%j.out
# Step 2 of the stress check: QE single points (forces + stress) on the held-out frames, SLURM_NTASKS/16 at a time x 16 ranks
# 2026-12-13: moved from mpi (64 ranks) to shared (p-shared allows 32 CPUs per job): mpi was full, 14/14 nodes.
# DP-GEN fp single points take ~1.5-2 min on 16 ranks, so ~60 frames, 2 at a time: ~1.5 h.
# (the DP-GEN fp recipe), then conversion to DeePMD npy with virial for dp test. NOT SUBMITTED.
#   cd ~/Lammps/stress_check && sbatch sbatch_qe_stress.sh      (after sbatch_heldout_md.sh has finished)
set -uo pipefail
S=/home/tomas.rojas_s/Lammps/stress_check; cd $S
module purge; module load gnu15 openmpi5 qe/7.5-cpu
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_GPU; export OMP_NUM_THREADS=1
python3 $S/make_qe_inputs.py $S
running=0
for d in $S/qe/*/; do
  grep -q "JOB DONE" $d/output 2>/dev/null && continue
  ( cd $d && srun --mpi=pmix --exact -n 16 -c 1 --mem=30G /opt/ohpc/pub/apps/qe-7.5-cpu/bin/pw.x -npool 1 -in input > output 2>err ) &
  running=$((running + 1))
  if [ $running -ge $((SLURM_NTASKS / 16)) ]; then wait -n; running=$((running - 1)); fi
done
wait
echo "QE: $(grep -l 'JOB DONE' $S/qe/*/output | wc -l) of $(ls -d $S/qe/*/ | wc -l) done; $(date)"
source /home/tomas.rojas_s/bin/miniforge3/etc/profile.d/conda.sh; conda activate deepmd-gpu
python3 - <<'PY'
import glob, os, collections, dpdata
S = "/home/tomas.rojas_s/Lammps/stress_check"
groups = collections.defaultdict(list)
for d in sorted(glob.glob(f"{S}/qe/*/")):
    out = os.path.join(d, "output")
    if not (os.path.exists(out) and "JOB DONE" in open(out).read()): continue
    groups[os.path.basename(d.rstrip("/")).split("_t")[0]].append(out)
for tag, outs in groups.items():
    ms = None
    for o in outs:
        s = dpdata.LabeledSystem(o, fmt="qe/pw/scf", type_map=["Al", "C", "Cl", "H", "N", "O"])
        assert "virials" in s.data, f"no stress parsed from {o}"
        if ms is None:
            ms = s
        else:
            ms.append(s)
    ms.to("deepmd/npy", f"{S}/heldout_npy/{tag}")
    print(tag, len(outs), "frames")
PY
