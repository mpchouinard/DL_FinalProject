#!/bin/bash
# Training only (MINT .npz already built). Same Slurm headers as mint_pilot_gpu.sh.

#SBATCH --job-name=mint_train
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mint_train_%j.out
#SBATCH --error=logs/mint_train_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"

module load python/3.11
module load cuda
source .venv/bin/activate

for f in \
  embeddings/mint_pilot_pairs.npz \
  embeddings/receptors_650M.npz \
  embeddings/peptides_650M.npz \
  Data/c_elegans_preprocessed.pkl
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -m src.mint_pilot
echo "Done: checkpoints/mint_pilot/metrics.json"