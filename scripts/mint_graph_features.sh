#!/bin/bash
# Extract per-residue MINT node features and cross-chain attention edge
# features at DeorphaNN's Arpeggio contacts for all 22,035 pairs.
#
#   cd ~/DL_FinalProject && sbatch scripts/mint_graph_features.sh
#
# Writes embeddings/mint_graph_features.h5 (resumable per receptor).
# Needs third_party/mint, models/mint.ckpt, Data/c_elegans_preprocessed.pkl,
# and unpacked Arpeggio contacts at $ARPEGGIO_DIR (default ~/deorphann/arpeggio).

#SBATCH --job-name=mintgfeat
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mintgfeat_%j.out
#SBATCH --error=logs/mintgfeat_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs embeddings models

module load python/3.11
module load cuda

if [[ ! -d .venv ]]; then
  echo "Missing .venv - see scripts/mint_pilot_gpu.sh for setup."
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
OUT="${MINT_GRAPH_CACHE:-embeddings/mint_graph_features.h5}"

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack DeorphaNN_training_arpeggio-contacts.zip first."
  exit 1
fi

for f in \
  models/mint.ckpt \
  Data/c_elegans_preprocessed.pkl \
  Data/gpcr_pockets.npz
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -c "import h5py, pyarrow, torch; assert torch.cuda.is_available(), 'No CUDA - check --gres=gpu and module load cuda'; print('GPU:', torch.cuda.get_device_name(0))"

export MINT_ROOT="${PWD}/third_party/mint"
export MINT_CHECKPOINT="${PWD}/models/mint.ckpt"

# Try batch size 8 first (fits easily on A100); fall back to 4 or 2 if VRAM is smaller.
python -u -m src.mint_graph_features \
  --contacts "$ARPEGGIO" \
  --out "$OUT" \
  --batch-size 8 \
  || python -u -m src.mint_graph_features \
  --contacts "$ARPEGGIO" \
  --out "$OUT" \
  --batch-size 4 \
  || python -u -m src.mint_graph_features \
  --contacts "$ARPEGGIO" \
  --out "$OUT" \
  --batch-size 2

echo "Done. Cache is $OUT"
