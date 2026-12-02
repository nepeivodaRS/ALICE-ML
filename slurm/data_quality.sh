#!/bin/bash
#SBATCH --job-name=data_quality
#SBATCH --partition=hep
#SBATCH --output=data_quality_%j.out
#SBATCH --error=data_quality_%j.err
#SBATCH --time=00:40:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1

cd ~/thesis/pp_simulations

module load GCC/12.3.0
module load OpenMPI/4.1.5
module load ROOT/6.30.06

export LD_LIBRARY_PATH="$HOME/thesis/software/pythia8317-install/lib:$HOME/thesis/software/fastjet-install/lib:$LD_LIBRARY_PATH"

root -l -b -q -e 'gSystem->Load("./libRootEvent.so");' \
     -e '.L data_quality.cc' \
     -e 'data_quality();'
