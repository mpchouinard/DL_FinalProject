#!/bin/bash -l
#SBATCH -J mint_embed
#SBATCH -o mint_%j.out
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00

# Embeds all 22035 receptor and peptide pairs with MINT.
# Submit it, then close your laptop. Slurm keeps it running.
#
# Full run:
#     sbatch run_mint.sh
#
# Smoke test on 64 pairs first, so we learn the real speed:
#     sbatch run_mint.sh --limit 64
#
# If the job dies or runs out of time, just submit it again.
# The script saves partial results and picks up where it stopped.
#
# Add -p with whatever partition the loss job used if this does not
# land on a GPU node.

module load python/3.11
cd ~/DL_FinalProject
source .venv-mint/bin/activate

export MINT_REPO=$HOME/mint
export MINT_CKPT=$HOME/mint/mint.ckpt

nvidia-smi
python -m src.embed_mint "$@"
