#!/bin/bash
# Per residue MINT vectors at the contact positions.
#
#   cd ~/DL_FinalProject && sbatch scripts/mint_residues.sh
#
# The existing MINT cache keeps one mean vector per chain per pair,
# which is what MINTWrapper returns. Averaging a receptor into one
# vector discards the cross chain attention that makes MINT worth
# using. This keeps the interface residues so the graph network can
# put a MINT vector on every node.
#
# 22035 pairs through a 650M pair model. GPU, resumable per receptor.
# Drop MINT_BATCH if CUDA runs out of memory.

#SBATCH --job-name=mintres
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/mintres_%j.out
#SBATCH --error=logs/mintres_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
BATCH="${MINT_BATCH:-4}"

for f in third_party/mint/setup.py models/mint.ckpt \
         third_party/mint/data/esm2_t33_650M_UR50D.json
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

# MINT is not on PyPI. Installing it is cheap when it is already there.
python -c "import mint" 2>/dev/null || pip install -q -e third_party/mint

python -c "import torch; assert torch.cuda.is_available(), 'No CUDA'; print('GPU:', torch.cuda.get_device_name(0))"

python -u -m src.mint_residues \
  --contacts "$ARPEGGIO" \
  --batch-size "$BATCH" \
  --out embeddings/mint_residues.h5

echo "Done. Cache is embeddings/mint_residues.h5"
