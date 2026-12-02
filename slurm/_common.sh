# Sourced by the job scripts. Submit jobs from the repository root:
#   sbatch slurm/ml_dataset.sh
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
ENV_FILE="${ALICE_ML_ENV:-$REPO/config/env.sh}"
if [ ! -f "$ENV_FILE" ]; then
    echo "Missing $ENV_FILE. Copy config/env.sh.example to config/env.sh and edit it." >&2
    exit 1
fi
source "$ENV_FILE"
mkdir -p "$ALICE_ML_OUTPUT"
