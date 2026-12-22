#!/bin/bash
#SBATCH --partition=mpi
#SBATCH --time=23:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --job-name="AIMD_DES"
#SBATCH --output=slurm_aimd_%j.out
#SBATCH --mail-user=tomas.rojas_s@ucr.ac.cr
#SBATCH --mail-type=END,FAIL

# Usage: sbatch run_aimd.sh md_1-1.3_T1000.in
# Timing estimate (rough): ~50 s/step on 64 cores for 132-atom cell → 5000 steps ≈ 3 days
#                           ~65 s/step on 64 cores for 140-atom cell → 5000 steps ≈ 4 days
# Chain runs with restart_mode = 'restart' in &CONTROL for longer trajectories

INPUT=${1:-md_1-1.3_T1000.in}
PREFIX=$(grep "prefix" "$INPUT" | awk -F"'" '{print $2}')

set -eo pipefail

module purge
module load qe/7.3.1-cpu

mkdir -p tmp

echo "Running: pw.x -in $INPUT"
echo "Prefix:  $PREFIX"
echo "Started: $(date)"

srun --mpi=pmix pw.x -npool 1 -in "$INPUT" > "${PREFIX}.out" 2>&1

echo "Finished: $(date)"
