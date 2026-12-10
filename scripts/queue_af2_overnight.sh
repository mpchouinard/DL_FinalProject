#!/bin/bash
# Queues the overnight AF2 hybrid pipeline on Turing (academic partition).
#
#   cd ~/DL_FinalProject && bash scripts/queue_af2_overnight.sh
#
# Wires:
#   1. pdb_bond_features.sh  (CPU: 3D pocket geometry, pLDDT, Arpeggio bonds)
#   2. af2_overnight_gpu.sh  (GPU: 6 arms x 10 folds x 9 seeds + ensemble)
#
# If embeddings/pair_features.h5 or embeddings/node_features.h5 are not in
# place yet (or pointed to via AF2_PAIRFEAT / AF2_NODEFEAT), also queues
# pair_features.sh -> node_features.sh automatically before the GPU run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs embeddings

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
FEATURES="${AF2_PAIRFEAT:-embeddings/pair_features.h5}"
NODES="${AF2_NODEFEAT:-embeddings/node_features.h5}"
PDB_BONDS="${PDB_BONDS_OUT:-embeddings/pdb_bond_features.h5}"

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack DeorphaNN_training_arpeggio-contacts.zip first."
  exit 1
fi

for f in Data/c_elegans_preprocessed.pkl Data/gpcr_pockets.npz; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

DEPS=""

if [[ ! -f "$FEATURES" ]]; then
  EDGES=$(sbatch --parsable scripts/pair_features.sh)
  echo "1a edge cache        : $EDGES"
  NODES_JOB=$(sbatch --parsable --dependency=afterok:"$EDGES" scripts/node_features.sh)
  echo "1b node cache        : $NODES_JOB  (waits on $EDGES)"
  DEPS="$NODES_JOB"
elif [[ ! -f "$NODES" ]]; then
  NODES_JOB=$(sbatch --parsable scripts/node_features.sh)
  echo "1b node cache        : $NODES_JOB"
  DEPS="$NODES_JOB"
else
  echo "using existing AF2 caches: $FEATURES and $NODES"
fi

if [[ ! -f "$PDB_BONDS" ]]; then
  PDB_JOB=$(sbatch --parsable scripts/pdb_bond_features.sh)
  echo "1c pdb bond/geom     : $PDB_JOB"
  if [[ -n "$DEPS" ]]; then
    DEPS="${DEPS}:${PDB_JOB}"
  else
    DEPS="$PDB_JOB"
  fi
else
  echo "using existing PDB bond/geom cache: $PDB_BONDS"
fi

if [[ -n "$DEPS" ]]; then
  TRAIN=$(AF2_PAIRFEAT="$FEATURES" \
    AF2_NODEFEAT="$NODES" \
    PDB_BONDS_OUT="$PDB_BONDS" \
    AF2_SEEDS=9 \
    AF2_OUT=af2_overnight_9seeds.csv \
    sbatch --parsable --export=ALL \
    --dependency=afterok:"$DEPS" \
    scripts/af2_overnight_gpu.sh)
  echo "2  af2 overnight     : $TRAIN  (waits on $DEPS)"
else
  TRAIN=$(AF2_PAIRFEAT="$FEATURES" \
    AF2_NODEFEAT="$NODES" \
    PDB_BONDS_OUT="$PDB_BONDS" \
    AF2_SEEDS=9 \
    AF2_OUT=af2_overnight_9seeds.csv \
    sbatch --parsable --export=ALL \
    scripts/af2_overnight_gpu.sh)
  echo "2  af2 overnight     : $TRAIN"
fi

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -n 30 logs/af2night_$TRAIN.out"
echo ""
echo "results table:"
echo "  af2_overnight_9seeds.csv"
