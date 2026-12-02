#!/bin/bash
#SBATCH -J ml_dataset
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=ml_dataset_%j.out

module load GCC/12.3.0
module load OpenMPI/4.1.5
module load ROOT/6.30.06

export LD_LIBRARY_PATH="$HOME/thesis/software/pythia8317-install/lib:$HOME/thesis/software/fastjet-install/lib:$LD_LIBRARY_PATH"

cd "$HOME/thesis/pp_simulations"

time ./ml_dataset
