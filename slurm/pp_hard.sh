#!/bin/bash
#SBATCH -J pp_hard_test
#SBATCH -t 03:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=pp_hard_test_%j.out

echo "Job started: $(date)"
echo "Running on: $(hostname)"

module load GCC/12.3.0
module load OpenMPI/4.1.5
module load ROOT/6.30.06

export LD_LIBRARY_PATH="$HOME/thesis/software/pythia8317-install/lib:$HOME/thesis/software/fastjet-install/lib:$LD_LIBRARY_PATH"

echo "Starting PYTHIA simulation"

time ./pp_hard

echo "Job finished: $(date)"


