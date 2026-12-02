#!/bin/bash
#SBATCH --job-name=BDT_training
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=BDT_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

python "$ALICE_ML_REPO/ml/bdt_residual.py" --input "ml_dataset${N_SOFT}.root"
