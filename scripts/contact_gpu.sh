#!/bin/bash
# Arpeggio contact masked attention vs open attention, all ten folds.
#
#   cd ~/DL_FinalProject && sbatch scripts/contact_gpu.sh
#
# Needs no MINT and no new embeddings, only the cached ESM-2 files and
# the extracted Arpeggio parquet folder. So it can run at the same time
# as the MINT job.

#SBATCH --job-name=contact
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/contact_%j.out
#SBATCH --error=logs/contact_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

module load python/3.11
module load cuda
source .venv/bin/activate

ARPEGGIO="${ARPEGGIO_DIR:-$HOME/deorphann/arpeggio}"

if [[ ! -d "$ARPEGGIO" ]]; then
  echo "Missing $ARPEGGIO - unpack DeorphaNN_training_arpeggio-contacts.zip first."
  exit 1
fi

for f in \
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

python scripts/compare_contact.py --contacts "$ARPEGGIO"
echo "Done. See contact_comparison.csv"
