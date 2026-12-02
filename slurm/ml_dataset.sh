#!/bin/bash
#SBATCH -J ml_dataset
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=ml_dataset_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

# Binary built from sim/ml_dataset.cc (see README, Build)
cd "$ALICE_ML_DATA"
time "$ALICE_ML_REPO/sim/ml_dataset" "$PP_HARD_FILE" "$PP_SOFT_FILE" \
    "$ALICE_ML_DATA/ml_dataset${N_SOFT}.root" "$N_SOFT"
