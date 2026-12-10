#!/bin/bash
# Queues the GNN work as two independent chains.
#
#   cd ~/DL_FinalProject && bash scripts/queue_gnn.sh
#
# Two chains on purpose, not one. MINT is the part most likely to
# fail, because it needs the vendored repo, the checkpoint and a
# 650M model that has never been run at this scale here. If it were
# one chain, a MINT failure at 3am would take the GNN down with it
# and the morning would have nothing in it.
#
#   chain A   graph nodes  ->  gnn
#             AlphaFold features only. No MINT dependency. This is
#             the one that should survive anything.
#
#   chain B   mint residues  ->  gnnmint
#             The novel arm. DeorphaNN put generic protein language
#             model features on their graph nodes. This puts MINT
#             there instead, which is what MINT was pretrained for.
#
# Chain B also trains gnn alongside gnnmint, so the two are compared
# on identical folds and seeds inside one run rather than across two.
#
# Expect about four hours end to end if both chains get GPUs.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

SEEDS="${GNN_SEEDS:-9}"
GRAPH_CACHE="embeddings/graph_nodes.h5"
MINT_CACHE="embeddings/mint_residues.h5"

if [[ ! -f embeddings/pair_features.h5 ]]; then
  echo "Missing embeddings/pair_features.h5 - the edges come from there."
  exit 1
fi

echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

# Chain A. Nodes, then the GNN on AlphaFold features alone.
NODES=$(sbatch --parsable scripts/graph_nodes.sh)
echo "A1 graph nodes : $NODES"

GNN=$(PAIRFEAT_ARMS="gnn" \
  PAIRFEAT_SEEDS="$SEEDS" \
  PAIRFEAT_OUT=gnn_9seeds.csv \
  PAIRFEAT_GRAPH="$GRAPH_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$NODES" \
  scripts/pairfeat_gpu.sh)
echo "A2 gnn         : $GNN  (waits on $NODES)"

# Chain B. MINT residues, then both graph arms together.
MINT=$(sbatch --parsable scripts/mint_residues.sh)
echo "B1 mint resid  : $MINT"

BOTH=$(PAIRFEAT_ARMS="gnn gnnmint" \
  PAIRFEAT_SEEDS="$SEEDS" \
  PAIRFEAT_OUT=gnnmint_9seeds.csv \
  PAIRFEAT_GRAPH="$GRAPH_CACHE" \
  PAIRFEAT_MINT="$MINT_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$MINT":"$NODES" \
  scripts/pairfeat_gpu.sh)
echo "B2 gnn+gnnmint : $BOTH  (waits on $MINT and $NODES)"

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -n 20 logs/gnodes_$NODES.out"
echo "  tail -n 20 logs/mintres_$MINT.out"
echo ""
echo "the two tables will be:"
echo "  gnn_9seeds.csv          GNN on AlphaFold features"
echo "  gnnmint_9seeds.csv      GNN with and without MINT nodes"
