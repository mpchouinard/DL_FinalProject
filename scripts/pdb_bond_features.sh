#!/bin/bash
# Extract 3D DeepTMHMM pocket geometry, pLDDT confidence, and Arpeggio
# biophysical bond-type features from DeorphaNN's relaxed PDB archive.
#
#   cd ~/DL_FinalProject && sbatch scripts/pdb_bond_features.sh
#
# CPU only (~5-10 min with 4 workers). Downloads DeorphaNN_training_relaxed-PDBs.zip
# (1.6 GB) to $PAIRFEAT_STAGING (default ~/deorphann/staging) if missing.

#SBATCH --job-name=pdbbonds
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/pdbbonds_%j.out
#SBATCH --error=logs/pdbbonds_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs embeddings

module load python/3.11
# shellcheck disable=SC1091
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
STAGING="${PAIRFEAT_STAGING:-$HOME/deorphann/staging}"
OUT="${PDB_BONDS_OUT:-embeddings/pdb_bond_features.h5}"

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

python -c "import h5py, pyarrow, numpy"
export HDF5_USE_FILE_LOCKING=FALSE

python -u -m src.pdb_bond_features \
  --contacts "$ARPEGGIO" \
  --staging "$STAGING" \
  --workers 4 \
  --keep \
  --out "$OUT"

echo "Done. Cache is $OUT"
