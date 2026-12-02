#!/bin/bash
#SBATCH -J pp_hard
#SBATCH -t 03:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=pp_hard_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

# Args: nEvents, output prefix (".root" is appended), seed
cd "$ALICE_ML_DATA"
time "$ALICE_ML_REPO/sim/pp_hard" "${N_EVENTS:-1000000}" "pp_hard" "${SEED:-$RANDOM$RANDOM}"
