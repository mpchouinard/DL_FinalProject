#!/bin/bash
# Build the per residue contact node cache for the GNN.
#
#   cd ~/DL_FinalProject && sbatch scripts/graph_nodes.sh
#
# The pooled node cache keeps four vectors a pair, which is all the
# pooled arms need. A graph network needs one node per residue, so
# this keeps the contact residues apart instead of averaging them.
# About 320 MB. CPU only, resumable.

#SBATCH --job-name=gnodes
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/gnodes_%j.out
#SBATCH --error=logs/gnodes_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
STAGING="${PAIRFEAT_STAGING:-$HOME/deorphann/staging}"

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack the Arpeggio contacts zip first."
  exit 1
fi

shopt -s nullglob
ARCHIVE_LIST=("$STAGING"/*_pair_representations.zip)
shopt -u nullglob
echo "staging: ${#ARCHIVE_LIST[@]} archives present"

if [[ ${#ARCHIVE_LIST[@]} -eq 0 ]]; then
  echo "No archives in $STAGING. This needs them and will refetch slowly."
fi

python -u -m src.graph_nodes \
  --contacts "$ARPEGGIO" \
  --staging "$STAGING" \
  --out embeddings/graph_nodes.h5

echo "Done. Cache is embeddings/graph_nodes.h5"
