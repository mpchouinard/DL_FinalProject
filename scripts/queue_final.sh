#!/bin/bash
# Queues the final run for the report.
#
#   cd ~/DL_FinalProject && bash scripts/queue_final.sh
#
# Runs on the login node and submits the real jobs with dependencies
# wired, so there is no job id to copy by hand.
#
#   1. confidence   download the 1.6 GB relaxed PDB archive and reduce
#                   each complex to six pLDDT scalars. CPU only.
#   2. all arms x9  all ten arms at nine seeds, ensembled
#   3. controls x25 the controls plus confonly at twenty five seeds
#
# What is new since the last chain. Two things.
#
# The confidence arms. AlphaFold's own pLDDT is the cheapest possible
# explanation for the 0.389 edge feature result and it was never
# tested. confonly is 513 parameters of pure confidence. If it scores
# near 0.389 the headline has to be rewritten, and that is worth
# knowing before the report goes in rather than after.
#
# Ensembling. Every run now also reports ens_map, which averages the
# seeds' predictions and scores once, instead of averaging each seed's
# score. DeorphaNN uses a ten model ensemble, so this is the like for
# like number. It costs nothing extra, because the seeds are trained
# either way.
#
# Each step waits on afterok, so a failure stops the chain instead of
# burning a GPU slot repeating the same crash. A stopped chain leaves
# the later jobs as DependencyNeverSatisfied, so cancel those by hand.
#
# If step 1 fails, nothing else runs. To get the ensembled numbers for
# the eight arms that need no confidence cache, submit that on its own:
#
#   PAIRFEAT_ARMS="edgesonly edgecount shuffled edgeattn pairfeat open nodesonly nodefeat" \
#   PAIRFEAT_SEEDS=9 PAIRFEAT_OUT=pairfeat_all_9seeds_ens.csv \
#   PAIRFEAT_NODES=embeddings/node_features.h5 \
#   sbatch --export=ALL scripts/pairfeat_gpu.sh
#
# Expect about six hours end to end.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/DL_FinalProject}"
mkdir -p logs

ALL_ARMS="edgesonly edgecount shuffled edgeattn pairfeat open nodesonly nodefeat confonly confall"
CONTROL_ARMS="edgesonly edgecount shuffled open confonly"

NODE_CACHE="embeddings/node_features.h5"
CONF_CACHE="embeddings/confidence_features.csv"

if [[ ! -f "$NODE_CACHE" ]]; then
  echo "Missing $NODE_CACHE"
  echo "Build it first with: sbatch scripts/node_features.sh"
  exit 1
fi

if [[ ! -f embeddings/pair_features.h5 ]]; then
  echo "Missing embeddings/pair_features.h5"
  echo "Build it first with: sbatch scripts/pair_features.sh"
  exit 1
fi

# Show what is already queued, so a second run of this script does not
# quietly submit a duplicate of something still pending.
echo "already in the queue:"
squeue -u "$USER" --format="%.10i %.10j %.8T %.10M %R" || true
echo ""

CONF=$(sbatch --parsable scripts/confidence_features.sh)
echo "1 confidence   : $CONF"

TIGHT=$(PAIRFEAT_ARMS="$ALL_ARMS" \
  PAIRFEAT_SEEDS=9 \
  PAIRFEAT_OUT=pairfeat_final_9seeds.csv \
  PAIRFEAT_NODES="$NODE_CACHE" \
  PAIRFEAT_CONFIDENCE="$CONF_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$CONF" \
  scripts/pairfeat_gpu.sh)
echo "2 all arms x9  : $TIGHT  (waits on $CONF)"

CONTROLS=$(PAIRFEAT_ARMS="$CONTROL_ARMS" \
  PAIRFEAT_SEEDS=25 \
  PAIRFEAT_OUT=pairfeat_final_controls_25seeds.csv \
  PAIRFEAT_CONFIDENCE="$CONF_CACHE" \
  sbatch --parsable --export=ALL \
  --dependency=afterok:"$TIGHT" \
  scripts/pairfeat_gpu.sh)
echo "3 controls x25 : $CONTROLS  (waits on $TIGHT)"

echo ""
echo "watch with:"
echo "  squeue -u \$USER"
echo "  tail -n 30 logs/conffeat_$CONF.out"
echo ""
echo "the two tables will be:"
echo "  pairfeat_final_9seeds.csv"
echo "  pairfeat_final_controls_25seeds.csv"
echo ""
echo "read the summary blocks with:"
echo "  for f in logs/pairfeatrun_*.out; do sed -n '/=== summary ===/,\$p' \"\$f\"; done"
