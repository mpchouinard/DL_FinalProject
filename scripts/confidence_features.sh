#!/bin/bash
# Build the AlphaFold confidence cache.
#
#   cd ~/DL_FinalProject && sbatch scripts/confidence_features.sh
#
# Downloads DeorphaNN's relaxed PDB archive, 1.6 GB, and reduces each
# complex to six pLDDT scalars. The output is a csv of about 2 MB.
#
# This is the cheap control the earlier runs never ran. If six numbers
# of AlphaFold confidence score near the 0.389 that the 128 dimensional
# edge features reach, the headline claim has to be rewritten.
#
# CPU only. Parsing 22035 PDB files is the slow part, not the download.

#SBATCH --job-name=conffeat
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/conffeat_%j.out
#SBATCH --error=logs/conffeat_%j.err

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

if [[ ! -f Data/c_elegans_preprocessed.pkl ]]; then
  echo "Missing Data/c_elegans_preprocessed.pkl"
  exit 1
fi

# Keep the archive. It is only 1.6 GB and refetching costs more than
# the disk does.
python -u -m src.confidence_features \
  --contacts "$ARPEGGIO" \
  --staging "$STAGING" \
  --keep \
  --out embeddings/confidence_features.csv

echo "Done. Cache is embeddings/confidence_features.csv"
