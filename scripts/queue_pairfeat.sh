#!/bin/bash
# Queues the whole pair representation pipeline back to back.
#
#   cd ~/DL_FinalProject && bash scripts/queue_pairfeat.sh
#
# This is not itself a batch job. It runs on the login node and submits
# the real jobs with the dependencies already wired, so there is no job
# id to copy by hand.
#
#   1. pair_features.sh   extract the edge features, CPU only
#   2. pairfeat_gpu.sh    train the three arms, needs a GPU
#
# Step 2 waits on afterok, so it only starts if step 1 exits clean. If
# step 1 fails, step 2 sits in the queue as DependencyNeverSatisfied
# and you cancel it by hand.
#
# Both steps are safe to rerun. Extraction skips receptors already in
# the cache, and the comparison refuses to start on a partial cache
# rather than training on zero vectors.
#
# Download the archives first, on the login node where it is 28x
# faster than on a compute node:
#   nohup python -u -m src.pair_features --download-only > ~/download.log 2>&1 &

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

STAGING="${PAIRFEAT_STAGING:-$HOME/deorphann/staging}"

# Count with a glob, not with ls piped into wc. Under set -e with
# pipefail a glob that matches nothing makes ls exit non zero, the
# pipeline inherits that, and the script dies before printing anything.
# nullglob turns an unmatched glob into an empty array instead.
shopt -s nullglob
ARCHIVE_LIST=("$STAGING"/*_pair_representations.zip)
PARTIAL_LIST=("$STAGING"/*.part)
shopt -u nullglob

echo "staging: ${#ARCHIVE_LIST[@]} complete archives, ${#PARTIAL_LIST[@]} still downloading"

if [[ ${#PARTIAL_LIST[@]} -gt 0 ]]; then
  echo ""
  echo "A download is still in progress. That is fine, the extraction"
  echo "will fetch anything missing itself, just far more slowly."
  echo "Press Ctrl-C now if you would rather wait for it to finish."
  echo ""
fi

EXTRACT=$(sbatch --parsable scripts/pair_features.sh)
echo "extraction : $EXTRACT"

TRAIN=$(sbatch --parsable --dependency=afterok:"$EXTRACT" scripts/pairfeat_gpu.sh)
echo "training   : $TRAIN  (waits on $EXTRACT)"

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -f logs/pairfeat_$EXTRACT.out"
echo "  tail -f logs/pairfeatrun_$TRAIN.out"
