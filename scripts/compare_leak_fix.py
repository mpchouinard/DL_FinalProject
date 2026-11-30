import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

NOTEBOOK = "CrossAttentionTraining.ipynb"
CELLS = [3, 5, 7, 9, 11, 13, 15]
EPOCHS = 20
SEED = 0


def load_notebook_namespace():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    ns = {"__name__": "nbmod"}
    for i in CELLS:
        src = "".join(nb["cells"][i]["source"])
        exec(compile(src, "<cell %d>" % i, "exec"), ns)
    return ns


def run_arm(ns, folds, arm, config):
    rows = []
    for fold_id in range(len(folds)):
        fold = folds[fold_id]
        val_pairs = fold["hyperparameter_tuning"] if arm == "leaky" else None
        t0 = time.time()
        model, _, val = ns["train_one_fold"](
            fold, config, ns["encoder"], seed=SEED,
            train_key="train_full", val_pairs=val_pairs,
        )
        test = ns["evaluate"](model, ns["encoder"], fold["test"])
        rows.append({
            "arm": arm, "fold": fold_id,
            "val_map": val["map"], "test_map": test["map"],
            "test_random_map": test["random_map"],
            "test_auroc": test["auroc"], "test_auprc": test["auprc"],
            "seconds": round(time.time() - t0, 1),
        })
        print("  %-5s fold %d  val %.4f  test %.4f  auroc %.4f  (%.0fs)"
              % (arm, fold_id, val["map"], test["map"], test["auroc"],
                 rows[-1]["seconds"]), flush=True)
    return rows


def main():
    ns = load_notebook_namespace()
    folds = ns["folds"]
    config = {
        "lr": 3e-4, "weight_decay": 0.1, "negatives_per_agonist": 10,
        "loss_fn": ns["focal_loss"], "batch_size": 32, "epochs": EPOCHS,
        "patience": 5, "select_by": "map", "grad_clip": 1.0,
        "model_factory": lambda: ns["CrossAttentionModel"](
            dropout=0.5, use_pocket_mask=True),
    }

    rows = []
    for arm in ["leaky", "fixed"]:
        print("=== arm: %s ===" % arm, flush=True)
        rows.extend(run_arm(ns, folds, arm, config))

    table = pd.DataFrame(rows)
    table.to_csv("leak_fix_comparison.csv", index=False)

    print("\n=== summary ===")
    for arm in ["leaky", "fixed"]:
        part = table[table["arm"] == arm]
        print("%-6s val mAP %.4f | test mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["val_map"].mean(), part["test_map"].mean(),
                 part["test_map"].std(), part["test_auroc"].mean()))

    wide = table.pivot(index="fold", columns="arm", values="test_map")
    wide["delta"] = wide["fixed"] - wide["leaky"]
    print("\nper-fold test mAP")
    print(wide.to_string())
    print("\nfixed wins %d of %d folds, mean delta %+.4f"
          % (int((wide["delta"] > 0).sum()), len(wide), wide["delta"].mean()))

    for arm in ["leaky", "fixed"]:
        part = table[table["arm"] == arm]
        print("corr(val_map, test_map) %-6s = %+.3f"
              % (arm, part["val_map"].corr(part["test_map"])))


if __name__ == "__main__":
    main()
