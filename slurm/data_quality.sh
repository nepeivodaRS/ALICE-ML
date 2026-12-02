#!/bin/bash
#SBATCH --job-name=data_quality
#SBATCH --partition=hep
#SBATCH --output=data_quality_%j.out
#SBATCH --error=data_quality_%j.err
#SBATCH --time=00:40:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

root -l -b -q -e "gSystem->Load(\"$ALICE_ML_REPO/sim/libRootEvent.so\");" \
     -e ".L $ALICE_ML_REPO/macros/data_quality.cc" \
     -e "data_quality(\"$PP_HARD_FILE\", \"$PP_SOFT_FILE\", \"$ALICE_ML_OUTPUT\");"
