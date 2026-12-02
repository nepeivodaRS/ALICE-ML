#!/bin/bash
#SBATCH --job-name=BDT_training
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=BDT_%j.out

cd "$HOME/thesis/pp_simulations"

python BDT.py
