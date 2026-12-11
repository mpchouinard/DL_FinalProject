#!/bin/bash
# Build peptide SMILES + ChemBERTa embeddings (if missing) and run the 10-fold
# chemical comparison against confall.
#
#   cd ~/DL_FinalProject && sbatch scripts/chem_gpu.sh

#SBATCH --job-name=chemrun
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/chemrun_%j.out
#SBATCH --error=logs/chemrun_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
source .venv/bin/activate

export HDF5_USE_FILE_LOCKING=FALSE

if [[ ! -f embeddings/peptide_chem.npz ]]; then
  python -u -m src.chem_features
fi

python -u scripts/run_chem_experiment.py \
  --seeds "${CHEM_SEEDS:-9}" \
  --out "${CHEM_OUT:-chem_comparison_9seeds.csv}"
