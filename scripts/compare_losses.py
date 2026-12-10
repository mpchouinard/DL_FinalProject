# ablation of the three losses (bce, weighted_bce, focal)
# Everything else is held fixed. Each fold runs a few seeds and the test
# scores get averaged. The summary also prints the smallest gap this setup
# could have found. Without that number a null result means nothing.
#
# Run it from the repo root:
#     python scripts/compare_losses.py

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())

NOTEBOOK = "CrossAttentionTraining.ipynb"

# The notebook cells that hold data, model, batching, losses, metrics, training.
CELLS = [3, 5, 7, 9, 11, 13, 15]

EPOCHS = 20
SEEDS = [0, 1, 2]
RANDOM_MAP = 0.0211

# t value for 95 percent confidence with 9 degrees of freedom.
T_CRITICAL = 2.26


# Runs the notebook's own code so this tests the real thing.
def load_notebook_namespace():
    notebook = json.load(open(NOTEBOOK, encoding="utf-8"))
    namespace = {"__name__": "nbmod"}
    for index in CELLS:
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, "<cell %d>" % index, "exec"), namespace)
    return namespace


# Builds the three losses. Weighted BCE is focal with the focusing turned off.
def build_arms(namespace):
    focal = namespace["focal_loss"]

    def weighted_bce(logits, targets):
        return focal(logits, targets, gamma=0.0, alpha=0.75)

    return [
        ("bce", namespace["bce_loss"]),
        ("weighted_bce", weighted_bce),
        ("focal", focal),
    ]


# The model is the same in every arm. Only the loss changes.
def build_base_config(namespace):
    def model_factory():
        return namespace["CrossAttentionModel"](dropout=0.5, use_pocket_mask=True)

    return {
        "lr": 3e-4,
        "weight_decay": 0.1,
        "negatives_per_agonist": 10,
        "batch_size": 32,
        "epochs": EPOCHS,
        "patience": 5,
        "select_by": "map",
        "grad_clip": 1.0,
        "model_factory": model_factory,
    }


# Trains one fold a few times and averages the test scores.
def run_fold(namespace, fold, config, arm, fold_id):
    start = time.time()
    maps = []
    aurocs = []

    for seed in SEEDS:
        model, weights, val = namespace["train_one_fold"](
            fold, config, namespace["encoder"], seed=seed, train_key="train")
        test = namespace["evaluate"](model, namespace["encoder"], fold["test"])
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
    print("  %-12s fold %d  mAP %.4f (+-%.4f)  auroc %.4f  (%.0fs)"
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

    print("%-13s vs %-13s delta %+.4f  t %+.2f  p %.3f  | %d/%d wins | could detect %.4f"
          % (left, right, differences.mean(), t_value, p_value,
             wins, len(differences), detectable))


def main():
    namespace = load_notebook_namespace()
    folds = namespace["folds"]
    arms = build_arms(namespace)
    base_config = build_base_config(namespace)

    rows = []
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        loss_fn = arms[arm_index][1]
        print("=== arm: %s ===" % arm, flush=True)

        config = dict(base_config)
        config["loss_fn"] = loss_fn

        for fold_id in range(len(folds)):
            rows.append(run_fold(namespace, folds[fold_id], config, arm, fold_id))

    table = pd.DataFrame(rows)
    table.to_csv("loss_comparison.csv", index=False)
    wide = table.pivot(index="fold", columns="arm", values="test_map")

    print("")
    print("=== summary ===")
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        part = table[table["arm"] == arm]
        print("%-13s mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["test_map"].mean(), part["test_map"].std(),
                 part["test_auroc"].mean()))
    print("%-13s mAP %.4f" % ("random", RANDOM_MAP))

    print("")
    print("per-fold test mAP")
    print(wide.to_string())

    print("")
    print("=== pairwise, paired across the folds ===")
    compare(wide, "focal", "bce")
    compare(wide, "focal", "weighted_bce")
    compare(wide, "weighted_bce", "bce")

    print("")
    print("A null result only means something when the detectable gap is")
    print("small next to the difference we would care about.")


if __name__ == "__main__":
    main()
