# MINT vs ESM-2 on the real folds.
#
# Nate's src/mint_pilot.py runs fold 0 on the pilot pair set. This runs
# all ten folds on every pair, so the numbers line up with our 0.136
# baseline and with DeorphaNN.
#
# Both arms use the exact same pooled head. The only thing that changes
# is where the vectors come from. ESM-2 reads each chain on its own.
# MINT reads both chains together, so its vectors already carry the
# cross chain information. That is the whole question being asked here.
#
# Run it from the repo root, after the embeddings exist:
#     python -m src.mint_full_pairs
#     python -m src.embed_mint --csv Data/mint_full_pairs.csv \
#         --out embeddings/mint_full_pairs.npz --batch-size 8
#     python scripts/compare_mint.py

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.cached_encoder import CachedEncoder
from src.mint_encoder import MintPairEncoder
from src.mint_pairs import pair_key, project_root
from src.pooled_model import PooledESMModel
from src.train_pooled import DEFAULT_CONFIG, evaluate, train_one_fold

EPOCHS = 30
SEEDS = [0, 1, 2]

# Average agonist rate per receptor. What random ranking scores.
RANDOM_MAP = 0.0211

# t value for 95 percent confidence with 9 degrees of freedom.
T_CRITICAL = 2.26

MINT_NPZ = "embeddings/mint_full_pairs.npz"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Both arms share this head, so any difference is the embeddings.
# No pocket mask here. MINT hands back one vector per chain, so there
# are no residues left to mask, and turning it on for ESM only would
# make the two arms differ in two ways instead of one.
def build_config():
    def model_factory():
        return PooledESMModel(input_dim=1280, use_pocket_mask=False, use_product=True)

    config = dict(DEFAULT_CONFIG)
    config["epochs"] = EPOCHS
    config["model_factory"] = model_factory
    return config


# Dies early if the MINT cache is missing pairs the folds need.
# Without this the run gets most of the way through and then throws a
# KeyError from deep inside a batch, which tells you nothing useful.
def check_coverage(folds, encoder):
    have = encoder.keys
    missing = 0
    total = 0

    for fold in folds:
        for split in ("train", "hyperparameter_tuning", "test"):
            part = fold[split]
            receptors = part["GPCR name"].to_numpy()
            peptides = part["Peptide"].to_numpy()

            for row in range(len(part)):
                total = total + 1
                if pair_key(receptors[row], peptides[row]) not in have:
                    missing = missing + 1

    if missing > 0:
        print("MINT cache is missing " + str(missing) + " of " + str(total)
              + " pairs the folds need.")
        print("The embedding job is probably not finished. Check it and rerun.")
        sys.exit(1)

    print("MINT cache covers every pair in every fold")


# Trains one fold a few times and averages the test scores.
def run_fold(fold, config, encoder, device, arm, fold_id):
    start = time.time()
    maps = []
    aurocs = []

    for seed in SEEDS:
        model, weights, val = train_one_fold(
            fold, config, encoder, device, seed=seed, train_key="train")
        test = evaluate(model, encoder, fold["test"])
        maps.append(test["map"])
        aurocs.append(test["auroc"])

    row = {
        "arm": arm,
        "fold": fold_id,
        "test_map": float(np.mean(maps)),
        "test_map_sd": float(np.std(maps, ddof=1)),
        "test_auroc": float(np.mean(aurocs)),
        "seconds": round(time.time() - start, 1),
    }
    print("  %-6s fold %d  mAP %.4f (+-%.4f)  auroc %.4f  (%.0fs)"
          % (arm, fold_id, row["test_map"], row["test_map_sd"],
             row["test_auroc"], row["seconds"]), flush=True)
    return row


# Paired comparison of two arms across the folds.
def compare(wide, left, right):
    differences = (wide[left] - wide[right]).to_numpy()
    t_value, p_value = stats.ttest_rel(wide[left], wide[right])

    wins = 0
    for value in differences:
        if value > 0:
            wins = wins + 1

    spread = differences.std(ddof=1)
    detectable = T_CRITICAL * spread / np.sqrt(len(differences))

    print("%-6s vs %-6s delta %+.4f  t %+.2f  p %.3f  | %d/%d wins | could detect %.4f"
          % (left, right, differences.mean(), t_value, p_value,
             wins, len(differences), detectable))


def main():
    root = Path(project_root())
    device = pick_device()
    print("device: " + device)

    mint_path = root / MINT_NPZ
    if not mint_path.is_file():
        print("Cannot find " + str(mint_path))
        print("Build it first with src.mint_full_pairs then src.embed_mint.")
        sys.exit(1)

    with open(root / "Data" / "c_elegans_preprocessed.pkl", "rb") as handle:
        data = pickle.load(handle)
    folds = data["folds"]
    print(str(len(folds)) + " folds loaded")

    mint_encoder = MintPairEncoder(str(mint_path), device=device)
    check_coverage(folds, mint_encoder)

    esm_encoder = CachedEncoder("650M", device=device)

    arms = [("mint", mint_encoder), ("esm", esm_encoder)]
    config = build_config()

    rows = []
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        encoder = arms[arm_index][1]
        print("=== arm: " + arm + " ===", flush=True)

        for fold_id in range(len(folds)):
            rows.append(run_fold(folds[fold_id], config, encoder, device, arm, fold_id))

    table = pd.DataFrame(rows)
    table.to_csv("mint_comparison.csv", index=False)
    wide = table.pivot(index="fold", columns="arm", values="test_map")

    print("")
    print("=== summary ===")
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        part = table[table["arm"] == arm]
        print("%-6s mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["test_map"].mean(), part["test_map"].std(),
                 part["test_auroc"].mean()))
    print("%-6s mAP %.4f" % ("random", RANDOM_MAP))
    print("%-6s mAP %.4f" % ("deorph", 0.45))

    print("")
    print("per-fold test mAP")
    print(wide.to_string())

    print("")
    print("=== paired across the folds ===")
    compare(wide, "mint", "esm")

    print("")
    print("A null result only means something when the detectable gap is")
    print("small next to the difference we would care about.")


if __name__ == "__main__":
    main()
