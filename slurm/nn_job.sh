#!/bin/bash
#SBATCH --job-name=ALICE_ML
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=ALICE_ML_%j.out

set -e

cd "$HOME/thesis/pp_simulations"

echo "================================"
echo "Starting ALICE neural network workflow"
echo "================================"

echo "Step 1: Running Models.py"
python Models.py

echo "Step 2: Running Baseline.py"
python Baseline.py

echo "Step 3: Running plot.py"
python plot.py

echo "================================"
echo "All scripts completed successfully"
echo "================================"

