"""Clean ablation: plain BCE vs weighted BCE vs focal loss.

Focal differs from plain BCE in two ways at once: the focusing term
(1 - p) ** gamma, and alpha, which upweights positives. Comparing focal
against plain BCE alone cannot tell those apart, so the middle arm is
weighted BCE, which is exactly focal_loss with gamma = 0.

    bce           plain, no class weighting
    weighted_bce  alpha = 0.75, no focusing      (focal_loss gamma=0)
    focal         alpha = 0.75, gamma = 2        (the current default)

Everything else is held fixed. Each fold runs several seeds and the test
scores are averaged. The summary prints the smallest difference this setup
could have detected, which is what makes a null result meaningful.

Run from the repo root:
    python scripts/compare_losses.py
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
    focal = ns["focal_loss"]

    arms = [
        ("bce", ns["bce_loss"]),
        ("weighted_bce", lambda lg, tg: focal(lg, tg, gamma=0.0, alpha=0.75)),
        ("focal", focal),
    ]

    base = {
        "lr": 3e-4, "weight_decay": 0.1, "negatives_per_agonist": 10,
        "batch_size": 32, "epochs": EPOCHS, "patience": 5,
        "select_by": "map", "grad_clip": 1.0,
        "model_factory": lambda: ns["CrossAttentionModel"](
            dropout=0.5, use_pocket_mask=True),
    }

    rows = []
    for arm, loss_fn in arms:
        print("=== arm: %s ===" % arm, flush=True)
        config = {**base, "loss_fn": loss_fn}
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
                "seconds": round(time.time() - t0, 1),
            })
            print("  %-12s fold %d  mAP %.4f (+-%.4f)  auroc %.4f  (%.0fs)"
                  % (arm, fold_id, rows[-1]["test_map"], rows[-1]["test_map_sd"],
                     rows[-1]["test_auroc"], rows[-1]["seconds"]), flush=True)

    table = pd.DataFrame(rows)
    table.to_csv("loss_comparison.csv", index=False)
    wide = table.pivot(index="fold", columns="arm", values="test_map")

    print("\n=== summary ===")
    for arm, _ in arms:
        part = table[table["arm"] == arm]
        print("%-13s mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["test_map"].mean(), part["test_map"].std(),
                 part["test_auroc"].mean()))
    print("random        mAP 0.0211")

    print("\nper-fold test mAP")
    print(wide.to_string())

    print("\n=== pairwise (paired across 10 folds) ===")
    pairs = [("focal", "bce"), ("focal", "weighted_bce"), ("weighted_bce", "bce")]
    for a, b in pairs:
        d = (wide[a] - wide[b]).to_numpy()
        t, p = stats.ttest_rel(wide[a], wide[b])
        detect = 2.26 * d.std(ddof=1) / np.sqrt(len(d))
        print("%-13s vs %-13s delta %+.4f  t %+.2f  p %.3f  | %d/%d wins | could detect %.4f"
              % (a, b, d.mean(), t, p, int((d > 0).sum()), len(d), detect))

    print("\nA null result is only meaningful if 'could detect' is small")
    print("relative to the differences we care about.")


if __name__ == "__main__":
    main()
