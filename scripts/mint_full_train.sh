#!/bin/bash
# MINT vs ESM-2 on all ten folds. Run after scripts/mint_full_gpu.sh.
#
#   cd ~/DL_FinalProject && sbatch scripts/mint_full_train.sh
#
# Writes mint_comparison.csv plus the paired per fold table in the log.

#SBATCH --job-name=mint_cmp
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mint_cmp_%j.out
#SBATCH --error=logs/mint_cmp_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
source .venv/bin/activate

for f in \
  embeddings/mint_full_pairs.npz \
  embeddings/receptors_650M.npz \
  embeddings/peptides_650M.npz \
  Data/c_elegans_preprocessed.pkl
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python scripts/compare_mint.py
echo "Done. See mint_comparison.csv"
