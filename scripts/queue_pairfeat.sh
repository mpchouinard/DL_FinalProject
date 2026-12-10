#!/bin/bash
# Queues the whole pair representation pipeline back to back so it can
# run unattended.
#
#   cd ~/DL_FinalProject && bash scripts/queue_pairfeat.sh
#
# This is not itself a batch job. It runs on the login node and submits
# the real jobs with the dependencies wired, so there is no job id to
# copy by hand.
#
#   1. edge cache    verify or finish the edge features, CPU only.
#                    Cheap to repeat, it skips receptors already done.
#   2. node cache    pool DeorphaNN's node features, CPU only, 10 min
#   3. all arms x3   all eight arms at three seeds, the fast answer
#   4. controls x25  the three decisive arms at twenty five seeds, so
#                    the controls are properly powered
#   5. all arms x9   everything again at nine seeds
#
# Step 4 comes before step 5 on purpose. The controls decide whether
# the 0.3888 edgesonly result is real, so they matter more than extra
# precision on the arms that only extend it. If the chain gets cut
# short, the important numbers are already in.
#
# Each step waits on afterok, so a failure stops the chain instead of
# burning a GPU slot repeating the same crash. A stopped chain leaves
# the later jobs queued as DependencyNeverSatisfied, so cancel those by
# hand.
#
# Expect about six hours end to end.
#
# The archives must already be in staging. Download them on the login
# node, where it is several times faster than on a compute node:
#   nohup python -u -m src.pair_features --download-only > ~/download.log 2>&1 &

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

STAGING="${PAIRFEAT_STAGING:-$HOME/deorphann/staging}"

ALL_ARMS="edgesonly edgecount shuffled edgeattn pairfeat open nodesonly nodefeat"
CONTROL_ARMS="edgesonly edgecount shuffled open"
NODE_CACHE="embeddings/node_features.h5"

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

if [[ ${#ARCHIVE_LIST[@]} -eq 0 ]]; then
  echo ""
  echo "No archives in $STAGING. The node extraction needs them."
  echo "Download them first, see the comment at the top of this file."
  exit 1
fi

# Show what is already queued, so a second run of this script does not
# quietly submit a duplicate of something still pending.
echo ""
echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

EDGES=$(sbatch --parsable scripts/pair_features.sh)
echo "1 edge cache   : $EDGES"

NODES=$(sbatch --parsable \
  --dependency=afterok:"$EDGES" \
  scripts/node_features.sh)
echo "2 node cache   : $NODES  (waits on $EDGES)"

FAST=$(PAIRFEAT_ARMS="$ALL_ARMS" \
  PAIRFEAT_SEEDS=3 \
  PAIRFEAT_OUT=pairfeat_all_3seeds.csv \
  PAIRFEAT_NODES="$NODE_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$NODES" \
  scripts/pairfeat_gpu.sh)
echo "3 all arms x3  : $FAST  (waits on $NODES)"

CONTROLS=$(PAIRFEAT_ARMS="$CONTROL_ARMS" \
  PAIRFEAT_SEEDS=25 \
  PAIRFEAT_OUT=pairfeat_controls_25seeds.csv \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$FAST" \
  scripts/pairfeat_gpu.sh)
echo "4 controls x25 : $CONTROLS  (waits on $FAST)"

TIGHT=$(PAIRFEAT_ARMS="$ALL_ARMS" \
  PAIRFEAT_SEEDS=9 \
  PAIRFEAT_OUT=pairfeat_all_9seeds.csv \
  PAIRFEAT_NODES="$NODE_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$CONTROLS" \
  scripts/pairfeat_gpu.sh)
echo "5 all arms x9  : $TIGHT  (waits on $CONTROLS)"

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -n 40 logs/pairfeatrun_$FAST.out"
echo ""
echo "when it is all done, the four tables are:"
echo "  pairfeat_all_3seeds.csv"
echo "  pairfeat_controls_25seeds.csv"
echo "  pairfeat_all_9seeds.csv"
echo ""
echo "read the summary blocks with:"
echo "  tail -n 40 logs/pairfeatrun_*.out"
