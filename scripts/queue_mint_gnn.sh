#!/bin/bash
# Queues MINT graph feature extraction followed by 10-fold MINT GNN training.
#
#   cd ~/DL_FinalProject && bash scripts/queue_mint_gnn.sh
#
# Runs on the Turing login node and wires --dependency=afterok so training
# starts automatically once embeddings/mint_graph_features.h5 is complete.
# If the feature extraction job times out or fails, resubmit this script:
# src.mint_graph_features resumes from the last completed receptor.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
CACHE="${MINT_GRAPH_CACHE:-embeddings/mint_graph_features.h5}"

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

echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

EXTRACT=$(sbatch --parsable scripts/mint_graph_features.sh)
echo "1 mint graph features : $EXTRACT"

TRAIN=$(MINT_GRAPH_CACHE="$CACHE" \
  MINTGNN_ARMS="mint_gnn mint_gnn_focal mint_gnn_pocket mint_gnn_shuffled" \
  MINTGNN_SEEDS=10 \
  MINTGNN_OUT=mint_gnn_comparison.csv \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$EXTRACT" \
  scripts/mint_gnn_gpu.sh)
echo "2 mint gnn 10-fold    : $TRAIN  (waits on $EXTRACT)"

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -n 30 logs/mintgfeat_$EXTRACT.out"
echo "  tail -n 30 logs/mintgnn_$TRAIN.out"
echo ""
echo "when complete, results land in:"
echo "  mint_gnn_comparison.csv"
