"""A/B test per-receptor loss weighting.

Both arms are identical except for config["receptor_weighting"], which scales
every pair's loss by 1 / (its receptor's agonist count), rescaled to mean 1.
Each fold runs several seeds and the test scores are averaged, which cuts the
within-fold noise that swamped the last comparison.

Run from the repo root:
    python scripts/compare_receptor_weighting.py
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())

NOTEBOOK = "CrossAttentionTraining.ipynb"
CELLS = [3, 5, 7, 9, 11, 13, 15]
EPOCHS = 20
SEEDS = [0, 1, 2]


def load_notebook_namespace():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    ns = {"__name__": "nbmod"}
    for i in CELLS:
        exec(compile("".join(nb["cells"][i]["source"]), "<cell %d>" % i, "exec"), ns)
    return ns


def main():
    ns = load_notebook_namespace()
    folds = ns["folds"]

    base = {
        "lr": 3e-4, "weight_decay": 0.1, "negatives_per_agonist": 10,
        "loss_fn": ns["focal_loss"], "batch_size": 32, "epochs": EPOCHS,
        "patience": 5, "select_by": "map", "grad_clip": 1.0,
        "model_factory": lambda: ns["CrossAttentionModel"](
            dropout=0.5, use_pocket_mask=True),
    }

    rows = []
    for arm, weighting in [("plain", False), ("weighted", True)]:
        print("=== arm: %s ===" % arm, flush=True)
        config = {**base, "receptor_weighting": weighting}
        for fold_id in range(len(folds)):
            t0 = time.time()
            maps, aurocs = [], []
            for seed in SEEDS:
                model, _, _ = ns["train_one_fold"](
                    folds[fold_id], config, ns["encoder"], seed=seed,
                    train_key="train")
                test = ns["evaluate"](model, ns["encoder"], folds[fold_id]["test"])
                maps.append(test["map"])
                aurocs.append(test["auroc"])
            rows.append({
                "arm": arm, "fold": fold_id,
                "test_map": float(np.mean(maps)),
                "test_map_sd": float(np.std(maps, ddof=1)),
                "test_auroc": float(np.mean(aurocs)),
                "random_map": folds[fold_id]["test"].groupby("GPCR name")["binds"].mean().mean(),
                "seconds": round(time.time() - t0, 1),
            })
            print("  %-8s fold %d  test mAP %.4f (+-%.4f over %d seeds)  auroc %.4f  (%.0fs)"
                  % (arm, fold_id, rows[-1]["test_map"], rows[-1]["test_map_sd"],
                     len(SEEDS), rows[-1]["test_auroc"], rows[-1]["seconds"]), flush=True)

    table = pd.DataFrame(rows)
    table.to_csv("receptor_weighting_comparison.csv", index=False)

    print("\n=== summary ===")
    for arm in ["plain", "weighted"]:
        part = table[table["arm"] == arm]
        print("%-9s test mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["test_map"].mean(), part["test_map"].std(), part["test_auroc"].mean()))
    print("random    test mAP %.4f" % table["random_map"].mean())

    wide = table.pivot(index="fold", columns="arm", values="test_map")
    wide["delta"] = wide["weighted"] - wide["plain"]
    print("\nper-fold test mAP")
    print(wide.to_string())

    d = wide["delta"].to_numpy()
    t, p = stats.ttest_rel(wide["weighted"], wide["plain"])
    print("\nweighted wins %d of %d folds" % (int((d > 0).sum()), len(d)))
    print("mean delta %+.4f  sd %.4f  paired t = %.3f  p = %.3f" % (d.mean(), d.std(ddof=1), t, p))
    print("detectable at p<0.05 with n=%d: %.4f" % (len(d), 2.26 * d.std(ddof=1) / np.sqrt(len(d))))


if __name__ == "__main__":
    main()
