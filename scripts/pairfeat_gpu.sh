#!/bin/bash
# DeorphaNN pair representation edge features, all ten folds.
#
#   cd ~/DL_FinalProject && sbatch scripts/pairfeat_gpu.sh
#
# Needs the feature cache from scripts/pair_features.sh to be finished.
# The script refuses to start on a partial cache rather than training on
# zero vectors and reporting a false null.
#
# If the extraction job is still queued or running, chain this behind it:
#   sbatch --dependency=afterok:<extraction jobid> scripts/pairfeat_gpu.sh

#SBATCH --job-name=pfrun
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/pairfeatrun_%j.out
#SBATCH --error=logs/pairfeatrun_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
FEATURES="${PAIRFEAT_CACHE:-embeddings/pair_features.h5}"
SEEDS="${PAIRFEAT_SEEDS:-3}"
OUT="${PAIRFEAT_OUT:-pairfeat_comparison.csv}"

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack the Arpeggio contacts zip first."
  exit 1
fi

for f in \
  "$FEATURES" \
  embeddings/receptors_650M.npz \
  embeddings/peptides_650M.npz \
  Data/c_elegans_preprocessed.pkl
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -c "import torch; assert torch.cuda.is_available(), 'No CUDA'; print('GPU:', torch.cuda.get_device_name(0))"

echo "seeds: $SEEDS   writing: $OUT"

python -u scripts/compare_pairfeat.py \
  --contacts "$ARPEGGIO" \
  --features "$FEATURES" \
  --seeds "$SEEDS" \
  --out "$OUT"
echo "Done. See $OUT"
