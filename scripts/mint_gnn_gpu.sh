#!/bin/bash
# Train and evaluate DeorphaNN's Arpeggio + DeepTMHMM GNN with MINT features
# across all ten phylogenetic GPCR-family folds.
#
#   cd ~/DL_FinalProject && sbatch scripts/mint_gnn_gpu.sh
#
# Needs embeddings/mint_graph_features.h5 from scripts/mint_graph_features.sh.
#
# Optional env overrides (pass with --export=ALL):
#   MINTGNN_ARMS     space-separated arm names
#   MINTGNN_SEEDS    seeds per fold (default 10)
#   MINTGNN_EPOCHS   epochs per seed for DeorphaNN recipe (default 29)
#   MINTGNN_OUT      output csv (default mint_gnn_comparison.csv)
#
# Example:
#   MINTGNN_ARMS="mint_gnn mint_gnn_shuffled" MINTGNN_SEEDS=10 \
#     sbatch --export=ALL scripts/mint_gnn_gpu.sh

#SBATCH --job-name=mintgnn
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mintgnn_%j.out
#SBATCH --error=logs/mintgnn_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
# shellcheck disable=SC1091
source .venv/bin/activate

FEATURES="${MINT_GRAPH_CACHE:-embeddings/mint_graph_features.h5}"
SEEDS="${MINTGNN_SEEDS:-10}"
EPOCHS="${MINTGNN_EPOCHS:-29}"
OUT="${MINTGNN_OUT:-mint_gnn_comparison.csv}"

RAW_ARMS="${MINTGNN_ARMS:-}"
ARMS=$(echo "$RAW_ARMS" | tr ' ' ',')

for f in \
  "$FEATURES" \
  Data/c_elegans_preprocessed.pkl \
  Data/gpcr_pockets.npz
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -c "import h5py, torch; assert torch.cuda.is_available(), 'No CUDA - check --gres=gpu and module load cuda'; print('GPU:', torch.cuda.get_device_name(0))"

echo "features: $FEATURES"
echo "arms    : ${ARMS:-default}"
echo "seeds   : $SEEDS"
echo "epochs  : $EPOCHS"
echo "out     : $OUT"

CMD=(python -u scripts/compare_mint_gnn.py
     --features "$FEATURES"
     --seeds "$SEEDS"
     --epochs "$EPOCHS"
     --out "$OUT")

if [[ -n "$ARMS" ]]; then
  CMD+=(--arms "$ARMS")
fi

"${CMD[@]}"
echo "Done. See $OUT"
