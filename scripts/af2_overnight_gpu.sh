#!/bin/bash
# Overnight 10-fold AF2 hybrid run: confidence+3D geometry, multi-head edge
# attention + bond types + gpcrweight, GBDT, and late-fusion ensemble.
#
#   cd ~/DL_FinalProject && sbatch scripts/af2_overnight_gpu.sh
#
# Needs:
#   embeddings/pair_features.h5
#   embeddings/node_features.h5
#   embeddings/pdb_bond_features.h5 (from scripts/pdb_bond_features.sh)

#SBATCH --job-name=af2night
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/af2night_%j.out
#SBATCH --error=logs/af2night_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
# shellcheck disable=SC1091
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"
FEATURES="${AF2_PAIRFEAT:-embeddings/pair_features.h5}"
NODES="${AF2_NODEFEAT:-embeddings/node_features.h5}"
PDB_BONDS="${PDB_BONDS_OUT:-embeddings/pdb_bond_features.h5}"
SEEDS="${AF2_SEEDS:-9}"
OUT="${AF2_OUT:-af2_overnight_9seeds.csv}"
RAW_ARMS="${AF2_ARMS:-}"
ARMS=$(echo "$RAW_ARMS" | tr ' ' ',')

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack DeorphaNN_training_arpeggio-contacts.zip first."
  exit 1
fi

for f in "$FEATURES" "$NODES" "$PDB_BONDS" Data/c_elegans_preprocessed.pkl; do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -c "import h5py, pyarrow, scipy, sklearn, torch; assert torch.cuda.is_available(), 'No CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
export HDF5_USE_FILE_LOCKING=FALSE

echo "features : $FEATURES"
echo "nodes    : $NODES"
echo "pdb_bonds: $PDB_BONDS"
echo "arms     : ${ARMS:-all}"
echo "seeds    : $SEEDS"
echo "out      : $OUT"

CMD=(python -u scripts/run_af2_overnight.py
     --contacts "$ARPEGGIO"
     --features "$FEATURES"
     --nodes "$NODES"
     --pdb-bonds "$PDB_BONDS"
     --seeds "$SEEDS"
     --out "$OUT")

if [[ -n "$ARMS" ]]; then
  CMD+=(--arms "$ARMS")
fi

"${CMD[@]}"
echo "Done. See $OUT"
