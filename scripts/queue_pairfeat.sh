#!/bin/bash
# Queues the whole pair representation pipeline back to back, so it can
# run unattended.
#
#   cd ~/DL_FinalProject && bash scripts/queue_pairfeat.sh
#
# This is not itself a batch job. It runs on the login node and submits
# the real jobs with the dependencies wired, so there is no job id to
# copy by hand.
#
#   1. extraction   build the edge feature cache, CPU only, skips any
#                   receptor already cached so it is cheap to repeat
#   2. three seeds  the answer run, about 50 minutes
#   3. nine seeds   the same three arms with three times the seeds, so
#                   each fold mean is tighter and the paired test can
#                   resolve a smaller effect, about 2.5 hours
#
# Step 3 exists because the contact arm could only detect an effect of
# 0.0480 at three seeds, which is why its 0.0227 gap came back as
# nothing. The paired test still runs across the ten folds, so the
# degrees of freedom do not change. What more seeds buy is less noise
# in each fold mean, which narrows the spread of the differences.
#
# Each step waits on afterok, so a failure stops the chain rather than
# burning a GPU slot repeating the same crash. A stopped chain leaves
# the later jobs queued as DependencyNeverSatisfied, so cancel those by
# hand.
#
# Download the archives before any of this, on the login node:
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

# Show what is already queued, so a second run of this script does not
# quietly submit a duplicate of something still pending.
echo ""
echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

EXTRACT=$(sbatch --parsable scripts/pair_features.sh)
echo "extraction  : $EXTRACT"

FAST=$(sbatch --parsable \
  --dependency=afterok:"$EXTRACT" \
  --export=ALL,PAIRFEAT_SEEDS=3,PAIRFEAT_OUT=pairfeat_comparison.csv \
  scripts/pairfeat_gpu.sh)
echo "three seeds : $FAST  (waits on $EXTRACT)"

TIGHT=$(sbatch --parsable \
  --dependency=afterok:"$FAST" \
  --export=ALL,PAIRFEAT_SEEDS=9,PAIRFEAT_OUT=pairfeat_comparison_9seeds.csv \
  scripts/pairfeat_gpu.sh)
echo "nine seeds  : $TIGHT  (waits on $FAST)"

echo ""
echo "in the morning, read these:"
echo "  tail -n 30 logs/pairfeatrun_$FAST.out"
echo "  tail -n 30 logs/pairfeatrun_$TIGHT.out"
echo ""
echo "or just:"
echo "  cd ~/DL_FinalProject && column -s, -t pairfeat_comparison.csv"
