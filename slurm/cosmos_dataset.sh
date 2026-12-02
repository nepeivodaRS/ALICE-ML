#!/bin/bash
#SBATCH -J cosmos_dataset
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=cosmos_dataset_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

cd "$ALICE_ML_DATA"
time "$ALICE_ML_REPO/sim/cosmos_dataset" "$PP_HARD_FILE" "$PP_SOFT_FILE" \
    "$ALICE_ML_DATA/cosmos_dataset.root" "$N_SOFT"
