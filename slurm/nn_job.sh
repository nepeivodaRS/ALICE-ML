#!/bin/bash
#SBATCH --job-name=ALICE_ML
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=ALICE_ML_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/_common.sh"

echo "VAE + MLP on latent space"
python "$ALICE_ML_REPO/ml/train_vae.py" --input "ml_dataset${N_SOFT}.root"
echo "Done"
