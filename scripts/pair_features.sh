#!/bin/bash
# Build the DeorphaNN per edge interaction feature cache.
#
#   cd ~/DL_FinalProject && sbatch scripts/pair_features.sh
#
# Downloads one pair representation archive at a time from Zenodo,
# keeps only the ~30 contact edges per pair, then deletes the archive.
# Peak disk is about 1.2 GB and the end result is roughly 340 MB.
#
# CPU only. No GPU, so this can run alongside anything on a GPU node.
# Resumable: resubmit and it carries on from the last finished receptor.
#
# Smoke test one receptor first on the login node if you want:
#   source .venv/bin/activate
#   python -m src.pair_features --contacts ~/deorphann/arpeggio --limit 1

#SBATCH --job-name=pairfeat
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/pairfeat_%j.out
#SBATCH --error=logs/pairfeat_%j.err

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

mkdir -p "$STAGING"
df -h "$STAGING" | tail -n 1

# --keep leaves the archives in staging instead of deleting each one
# after use. They cost 37 GB on a filesystem with hundreds of TB free,
# and refetching them takes about four hours, so keeping them is the
# cheap side of that trade. Delete the staging folder by hand once the
# cache is built and the training has run.
python -u -m src.pair_features \
  --contacts "$ARPEGGIO" \
  --staging "$STAGING" \
  --out embeddings/pair_features.h5 \
  --keep

echo "Done. Cache is embeddings/pair_features.h5"
