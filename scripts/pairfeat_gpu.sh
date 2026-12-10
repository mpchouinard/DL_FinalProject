#!/bin/bash
# Run the pair representation arms on all ten folds.
#
#   cd ~/DL_FinalProject && sbatch scripts/pairfeat_gpu.sh
#
# Needs the edge cache from scripts/pair_features.sh. The two node arms
# also need the node cache from scripts/node_features.sh.
#
# Everything is set through the environment, so one script covers
# every run:
#
#   PAIRFEAT_ARMS    arm names, separated by spaces
#   PAIRFEAT_SEEDS   seeds per fold
#   PAIRFEAT_OUT     output csv
#   PAIRFEAT_NODES   node cache path, only the node arms need it
#
# Set them in the submitting shell and pass --export=ALL:
#
#   PAIRFEAT_ARMS="nodesonly nodefeat" sbatch --export=ALL scripts/pairfeat_gpu.sh
#
# Arm names are space separated rather than comma separated because
# sbatch --export splits its own argument on commas. This script
# converts the spaces to commas before calling Python.
#
# scripts/queue_pairfeat.sh sets all of this for you.
#
# The script refuses to start on a partial cache rather than training
# on zero vectors and reporting a false null.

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
NODES="${PAIRFEAT_NODES:-}"
CONFIDENCE="${PAIRFEAT_CONFIDENCE:-}"
GRAPH="${PAIRFEAT_GRAPH:-}"
MINT="${PAIRFEAT_MINT:-}"

# Arms arrive space separated because sbatch --export splits on commas.
RAW_ARMS="${PAIRFEAT_ARMS:-}"
ARMS=$(echo "$RAW_ARMS" | tr ' ' ',')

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

echo "arms : ${ARMS:-default}"
echo "seeds: $SEEDS"
echo "out  : $OUT"
echo "nodes: ${NODES:-none}"
echo "conf : ${CONFIDENCE:-none}"
echo "graph: ${GRAPH:-none}"
echo "mint : ${MINT:-none}"

CMD=(python -u scripts/compare_pairfeat.py
     --contacts "$ARPEGGIO"
     --features "$FEATURES"
     --seeds "$SEEDS"
     --out "$OUT")

if [[ -n "$ARMS" ]]; then
  CMD+=(--arms "$ARMS")
fi

if [[ -n "$NODES" ]]; then
  CMD+=(--nodes "$NODES")
fi

if [[ -n "$CONFIDENCE" ]]; then
  CMD+=(--confidence "$CONFIDENCE")
fi

if [[ -n "$GRAPH" ]]; then
  CMD+=(--graph-nodes "$GRAPH")
fi

if [[ -n "$MINT" ]]; then
  CMD+=(--mint "$MINT")
fi

"${CMD[@]}"
echo "Done. See $OUT"
