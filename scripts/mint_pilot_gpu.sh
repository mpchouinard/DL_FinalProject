#!/bin/bash
# Submit on Turing login node:
#   cd ~/DL_FinalProject && mkdir -p logs && sbatch scripts/mint_pilot_gpu.sh
#
# CS 541 on Turing (sacctmgr shows Account=cs541, QOS long/short/quick):
#   #SBATCH --account=cs541  and  --partition=short  (required together)
#
# Other users: sacctmgr show associations user=$USER format=Account,Partition,QOS -p
# and match --account + --partition to that output.

#SBATCH --job-name=mint_pilot
#SBATCH --account=cs541
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mint_pilot_%j.out
#SBATCH --error=logs/mint_pilot_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs checkpoints/mint_pilot embeddings models

module load python/3.11
module load cuda

if [[ ! -d .venv ]]; then
  echo "Missing .venv — run once on login: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ ! -f models/mint.ckpt ]]; then
  echo "Missing models/mint.ckpt — download once on login (see README MINT section)."
  exit 1
fi

export MINT_ROOT="${PWD}/third_party/mint"
export MINT_CHECKPOINT="${PWD}/models/mint.ckpt"

python -c "import torch; assert torch.cuda.is_available(), 'No CUDA — check --gres=gpu and module load cuda'; print('GPU:', torch.cuda.get_device_name(0))"

python -m src.mint_pairs

python -m src.embed_mint --batch-size 2 || python -m src.embed_mint --batch-size 1 --truncation 512 --force

python -m src.mint_pilot

echo "Finished. See checkpoints/mint_pilot/metrics.json"