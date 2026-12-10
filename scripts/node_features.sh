#!/bin/bash
# Build the DeorphaNN node feature cache.
#
#   cd ~/DL_FinalProject && sbatch scripts/node_features.sh
#
# Reads gpcr_T.h5 and pep_T.h5 out of the archives already sitting in
# staging and pools them to four 128 vectors per pair. The result is
# about 45 MB.
#
# This only decompresses around 60 MB per receptor, against 717 MB for
# the interaction file, so it is much quicker than the edge extraction.
# CPU only. Resumable, so resubmitting carries on where it stopped.

#SBATCH --job-name=nodefeat
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/nodefeat_%j.out
#SBATCH --error=logs/nodefeat_%j.err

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

python -c "import h5py, pyarrow" || {
  echo "Missing h5py or pyarrow in the venv. Run:"
  echo "  source .venv/bin/activate && pip install h5py pyarrow"
  exit 1
}

# The archives should already be here from the edge extraction, which
# runs with --keep. Anything absent gets downloaded, which is slow on a
# compute node, so say how many are present before starting.
shopt -s nullglob
ARCHIVE_LIST=("$STAGING"/*_pair_representations.zip)
shopt -u nullglob
echo "staging: ${#ARCHIVE_LIST[@]} archives present"

python -u -m src.node_features \
  --contacts "$ARPEGGIO" \
  --staging "$STAGING" \
  --out embeddings/node_features.h5

echo "Done. Cache is embeddings/node_features.h5"
