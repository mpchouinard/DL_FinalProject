#!/bin/bash
# Run MINT + Arpeggio + DeepTMHMM GNN combined with AF2 pLDDT, 3D pocket
# geometry, and Arpeggio biophysical bond types across all 10 folds.
#
#   cd ~/DL_FinalProject && sbatch scripts/mint_plddt_gpu.sh
#
# Uses the already-built caches:
#   embeddings/mint_graph_features.h5  (from mint_graph_features.sh)
#   embeddings/pdb_bond_features.h5    (from pdb_bond_features.sh)
#
# Writes mint_plddt_comparison.csv (~20-30 min on Turing GPU).

#SBATCH --job-name=mintplddt
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/mintplddt_%j.out
#SBATCH --error=logs/mintplddt_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
# shellcheck disable=SC1091
source .venv/bin/activate

MINT_CACHE="${MINT_GRAPH_CACHE:-embeddings/mint_graph_features.h5}"
PDB_BONDS="${PDB_BONDS_OUT:-embeddings/pdb_bond_features.h5}"
SEEDS="${MINT_PLDDT_SEEDS:-9}"
OUT="${MINT_PLDDT_OUT:-mint_plddt_comparison.csv}"
RAW_ARMS="${MINT_PLDDT_ARMS:-}"
ARMS=$(echo "$RAW_ARMS" | tr ' ' ',')

for f in \
  "$MINT_CACHE" \
  "$PDB_BONDS" \
  Data/c_elegans_preprocessed.pkl \
  Data/gpcr_pockets.npz
do
  if [[ ! -f "$f" ]]; then
    echo "Missing required file: $f"
    exit 1
  fi
done

python -c "import h5py, scipy, torch; assert torch.cuda.is_available(), 'No CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
export HDF5_USE_FILE_LOCKING=FALSE

echo "mint_cache: $MINT_CACHE"
echo "pdb_bonds : $PDB_BONDS"
echo "arms      : ${ARMS:-all}"
echo "seeds     : $SEEDS"
echo "out       : $OUT"

CMD=(python -u scripts/run_mint_plddt.py
     --mint-cache "$MINT_CACHE"
     --pdb-bonds "$PDB_BONDS"
     --seeds "$SEEDS"
     --out "$OUT")

if [[ -n "$ARMS" ]]; then
  CMD+=(--arms "$ARMS")
fi

"${CMD[@]}"
echo "Done. See $OUT"
