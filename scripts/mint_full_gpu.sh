#!/bin/bash
# Embeds all 22035 pairs with MINT. This is the long job.
#
# Submit on the Turing login node:
#   cd ~/DL_FinalProject && mkdir -p logs && sbatch scripts/mint_full_gpu.sh
#
# The pilot covers about 900 pairs. This covers every pair, so the
# training numbers can be compared against our 0.136 baseline.
# Training is a separate job, scripts/mint_full_train.sh, so a failure
# there does not cost you the embedding run.

#SBATCH --job-name=mint_full
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mint_full_%j.out
#SBATCH --error=logs/mint_full_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs embeddings models

module load python/3.11
module load cuda

if [[ ! -d .venv ]]; then
  echo "Missing .venv - see scripts/mint_pilot_gpu.sh for the setup line."
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ ! -f models/mint.ckpt ]]; then
  echo "Missing models/mint.ckpt - download once on the login node."
  exit 1
fi

if [[ ! -f Data/c_elegans_preprocessed.pkl ]]; then
  echo "Missing Data/c_elegans_preprocessed.pkl"
  exit 1
fi

export MINT_ROOT="${PWD}/third_party/mint"
export MINT_CHECKPOINT="${PWD}/models/mint.ckpt"

python -c "import torch; assert torch.cuda.is_available(), 'No CUDA - check --gres=gpu and module load cuda'; print('GPU:', torch.cuda.get_device_name(0))"

python -m src.mint_full_pairs

# Batch 8 to keep 22035 pairs from taking all night. Falls back to 2 if
# the GPU runs out of memory. Do not add --truncation here. Our longest
# pair is 573 residues and cropping would damage 6 receptors.
python -m src.embed_mint \
  --csv Data/mint_full_pairs.csv \
  --out embeddings/mint_full_pairs.npz \
  --batch-size 8 \
  || python -m src.embed_mint \
  --csv Data/mint_full_pairs.csv \
  --out embeddings/mint_full_pairs.npz \
  --batch-size 2 --force

echo "Finished. Now run: sbatch scripts/mint_full_train.sh"
