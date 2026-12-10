# DeorphaNN's Arpeggio + DeepTMHMM graph neural network with MINT features.
#
#     python -u scripts/compare_mint_gnn.py --contacts ~/deorphann/arpeggio
#
# Runs across all ten phylogenetic GPCR-family folds using pre-extracted
# MINT node (1280-d + 3 DeepTMHMM role flags) and cross-attention edge
# (660-d) features built by src.mint_graph_features.
#
# Arms:
#   mint_gnn          DeorphaNN's exact training recipe (9 non-test folds,
#                     1:4 negative subsampling, 1/n_agonists sample
#                     weighting, label-smoothed CrossEntropyLoss, 90%
#                     bootstrap ensemble, GATv2Conv).
#   mint_gnn_focal    Same MINT + Arpeggio + DeepTMHMM GNN under our
#                     project's standard harness (8 train folds + HPT
#                     early stopping, 1:10 negatives, focal_loss), so it
#                     sits directly beside mint_comparison.csv and
#                     pairfeat_all_9seeds.csv.
#   mint_gnn_pocket   Same as mint_gnn, restricting Arpeggio contacts to
#                     DeepTMHMM ecl_or_pocket GPCR residues only.
#   mint_gnn_shuffled Control: donor-scrambled MINT node & edge vectors
#                     preserving graph topology and DeepTMHMM role flags.

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.mint_gnn import (
    DeepTMHMMMaskLookup,
    MintPeptideGNN,
    build_graph_cache,
    collate_graphs,
)
from src.mint_graph_features import load_mint_graph_features
from src.mint_pairs import pair_key, project_root
from src.pocket import load_pockets
from src.train_pooled import (
    focal_loss,
    metrics_from_scores,
    per_receptor_ap,
    sample_epoch_pairs,
    train_pairs_for,
    validation_for,
)

DEFAULT_ARMS = ("mint_gnn", "mint_gnn_focal", "mint_gnn_pocket", "mint_gnn_shuffled")
ALL_ARMS = DEFAULT_ARMS

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45
T_CRITICAL = 2.26
SHUFFLE_SEED = 1234

# DeorphaNN training defaults (DeorphaNN_training.ipynb Cell 44 & 50).
DEORPHA_EPOCHS = 29
DEORPHA_BATCH_SIZE = 128
DEORPHA_LR = 5e-4
DEORPHA_NEG_RATIO = 4
DEORPHA_HIDDEN = 64
DEORPHA_HEADS = 10
DEORPHA_DROPOUT = 0.5
DEORPHA_LABEL_SMOOTHING = 0.5
DEORPHA_BOOTSTRAP_FRAC = 0.9

# Project standard focal-loss harness defaults (compare_pairfeat.py).
FOCAL_EPOCHS = 30
FOCAL_PATIENCE = 5
FOCAL_BATCH_SIZE = 32
FOCAL_LR = 3e-4
FOCAL_WEIGHT_DECAY = 0.1
FOCAL_NEG_RATIO = 10
FOCAL_GRAD_CLIP = 1.0

MAX_MISSING_PAIRS = 50


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def check_coverage(folds, mint_table):
    needed = set()
    for fold in folds:
        for split in ("train", "hyperparameter_tuning", "test"):
            if split not in fold:
                continue
            part = fold[split]
            for g, p in zip(part["GPCR name"], part["Peptide"]):
                needed.add(pair_key(g, p))

    missing = [k for k in needed if k not in mint_table]
    print(f"pairs needed       : {len(needed)}")
    print(f"pairs in cache     : {len(needed) - len(missing)}")
    if len(missing) > MAX_MISSING_PAIRS:
        print(
            f"Missing {len(missing)} pairs; extraction is incomplete. Stopping."
        )
        sys.exit(1)
    if missing:
        print(f"warning: {len(missing)} missing pairs will use empty fallback")


def _empty_fallback_graph():
    from src.mint_gnn import TOTAL_NODE_DIM
    from src.mint_graph_features import EDGE_DIM

    return {
        "x": torch.zeros((1, TOTAL_NODE_DIM), dtype=torch.float32),
        "edge_index": torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.zeros((0, EDGE_DIM), dtype=torch.float32),
    }


def iterate_graph_batches(pairs_df, graph_cache, batch_size, shuffle, rng=None, weights=None):
    receptors = pairs_df["GPCR name"].to_numpy()
    peptides = pairs_df["Peptide"].to_numpy()
    labels = pairs_df["binds"].to_numpy().astype(np.int64)

    order = np.arange(len(pairs_df))
    if shuffle:
        rng.shuffle(order)

    fallback = _empty_fallback_graph()
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        graphs = [
            graph_cache.get(pair_key(str(receptors[i]), str(peptides[i])), fallback)
            for i in idx
        ]
        y = torch.as_tensor(labels[idx], dtype=torch.long)
        if weights is not None:
            w = torch.as_tensor(
                [weights[str(receptors[i])] for i in idx], dtype=torch.float32
            )
        else:
            w = None
        yield graphs, y, w


@torch.no_grad()
def score_pairs(model, graph_cache, pairs_df, device, batch_size=256):
    model.eval()
    scores = []
    probs = []
    for graphs, _, _ in iterate_graph_batches(
        pairs_df, graph_cache, batch_size, shuffle=False
    ):
        x, edge_index, edge_attr, batch = collate_graphs(graphs, device)
        logits = model(x, edge_index, edge_attr, batch)
        if model.out_channels == 2:
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
            s = logits.float()[:, 1]
        else:
            s = logits.float().squeeze(-1)
            p = torch.sigmoid(s)
        scores.append(s.cpu())
        probs.append(p.cpu())
    return torch.cat(scores).numpy(), torch.cat(probs).numpy()


def receptor_agonist_weights(train_df):
    counts = train_df.groupby("GPCR name")["binds"].sum()
    return {
        str(gpcr): 1.0 / float(max(int(cnt), 1))
        for gpcr, cnt in counts.items()
    }


def bootstrap_sample_pairs(train_df, frac, seed):
    if frac >= 1.0:
        return train_df
    rng = np.random.RandomState(seed)
    n_keep = max(1, int(round(len(train_df) * frac)))
    idx = rng.choice(len(train_df), size=n_keep, replace=True)
    return train_df.iloc[idx].reset_index(drop=True)


def train_fold_deorpha(
    fold,
    graph_cache,
    device,
    seed,
    hidden_channels=DEORPHA_HIDDEN,
    batch_size=DEORPHA_BATCH_SIZE,
    epochs=DEORPHA_EPOCHS,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_full = train_pairs_for(fold, "train_full")
    boot_train = bootstrap_sample_pairs(train_full, DEORPHA_BOOTSTRAP_FRAC, seed)
    weights = receptor_agonist_weights(boot_train)

    model = MintPeptideGNN(
        hidden_channels=hidden_channels,
        heads=DEORPHA_HEADS,
        gat_dropout=DEORPHA_DROPOUT,
        final_dropout=DEORPHA_DROPOUT,
        out_channels=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=DEORPHA_LR)

    for epoch in range(epochs):
        epoch_pairs = sample_epoch_pairs(
            boot_train, DEORPHA_NEG_RATIO, seed * 100 + epoch
        )
        model.train()
        for graphs, y, w in iterate_graph_batches(
            epoch_pairs,
            graph_cache,
            batch_size,
            shuffle=True,
            rng=rng,
            weights=weights,
        ):
            x, edge_index, edge_attr, batch = collate_graphs(graphs, device)
            optimizer.zero_grad()
            logits = model(x, edge_index, edge_attr, batch)
            loss_vec = F.cross_entropy(
                logits,
                y.to(device),
                label_smoothing=DEORPHA_LABEL_SMOOTHING,
                reduction="none",
            )
            loss = (loss_vec * w.to(device)).mean()
            loss.backward()
            optimizer.step()

    return model


def train_fold_focal(fold, graph_cache, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = MintPeptideGNN(
        hidden_channels=DEORPHA_HIDDEN,
        heads=DEORPHA_HEADS,
        gat_dropout=DEORPHA_DROPOUT,
        final_dropout=DEORPHA_DROPOUT,
        out_channels=1,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=FOCAL_LR, weight_decay=FOCAL_WEIGHT_DECAY
    )

    best_score = -1.0
    best_epoch = -1
    best_weights = None

    for epoch in range(FOCAL_EPOCHS):
        epoch_pairs = sample_epoch_pairs(
            train_pairs, FOCAL_NEG_RATIO, seed + epoch
        )
        model.train()
        for graphs, y, _ in iterate_graph_batches(
            epoch_pairs, graph_cache, FOCAL_BATCH_SIZE, shuffle=True, rng=rng
        ):
            x, edge_index, edge_attr, batch = collate_graphs(graphs, device)
            optimizer.zero_grad()
            logits = model(x, edge_index, edge_attr, batch).squeeze(-1)
            loss = focal_loss(logits, y.to(device).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FOCAL_GRAD_CLIP)
            optimizer.step()

        val_scores, _ = score_pairs(model, graph_cache, val_pairs, device)
        val = metrics_from_scores(val_pairs, val_scores)
        score = val["map"]

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        elif epoch - best_epoch >= FOCAL_PATIENCE:
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


def run_fold(fold, graph_cache, arm, device, fold_id, seeds, epochs):
    start = time.time()
    maps = []
    aurocs = []
    stacked_probs = []
    test_df = fold["test"]

    for seed in seeds:
        if arm == "mint_gnn_focal":
            model = train_fold_focal(fold, graph_cache, device, seed)
        else:
            model = train_fold_deorpha(
                fold, graph_cache, device, seed, epochs=epochs
            )
        scores, probs = score_pairs(model, graph_cache, test_df, device)
        metrics = metrics_from_scores(test_df, scores)
        maps.append(metrics["map"])
        aurocs.append(metrics["auroc"])
        stacked_probs.append(probs)

    ens_probs = np.mean(np.stack(stacked_probs, axis=0), axis=0)
    ens_metrics = metrics_from_scores(test_df, ens_probs)
    gpcr_aps = per_receptor_ap(test_df, ens_probs)

    row = {
        "arm": arm,
        "fold": fold_id,
        "test_map": float(np.mean(maps)),
        "test_map_sd": float(np.std(maps, ddof=1)) if len(maps) > 1 else 0.0,
        "test_auroc": float(np.mean(aurocs)),
        "ens_map": float(ens_metrics["map"]),
        "ens_auroc": float(ens_metrics["auroc"]),
        "seconds": round(time.time() - start, 1),
    }
    print(
        f"  {arm:<18s} fold {fold_id}  mAP {row['test_map']:.4f} "
        f"(+-{row['test_map_sd']:.4f})  ens {row['ens_map']:.4f}  "
        f"auroc {row['test_auroc']:.4f}  ({row['seconds']:.0f}s)",
        flush=True,
    )
    return row, gpcr_aps


def compare(wide, left, right):
    if left not in wide.columns or right not in wide.columns:
        return
    differences = (wide[left] - wide[right]).to_numpy()
    t_value, p_value = stats.ttest_rel(wide[left], wide[right])
    wins = int((differences > 0).sum())
    spread = differences.std(ddof=1)
    detectable = T_CRITICAL * spread / np.sqrt(len(differences))
    print(
        f"{left:<18s} vs {right:<18s} delta {differences.mean():+.4f}  "
        f"t {t_value:+.2f}  p {p_value:.4f}  | {wins}/{len(differences)} wins | "
        f"could detect {detectable:.4f}"
    )


def parse_arms(text):
    arms = []
    for piece in text.split(","):
        name = piece.strip()
        if not name:
            continue
        if name not in ALL_ARMS:
            raise ValueError(f"unknown arm: {name} (valid: {ALL_ARMS})")
        if name not in arms:
            arms.append(name)
    if not arms:
        raise ValueError("no arms specified")
    return arms


def main():
    root = project_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        default=os.path.join(root, "embeddings", "mint_graph_features.h5"),
        help="MINT graph cache built by src.mint_graph_features",
    )
    parser.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help="comma-separated arm names",
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=DEORPHA_EPOCHS)
    parser.add_argument("--out", default="mint_gnn_comparison.csv")
    args = parser.parse_args()

    arms = parse_arms(args.arms)
    seeds = list(range(args.seeds))
    device = torch.device(pick_device())
    print(f"device: {device}")

    with open(
        os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb"
    ) as handle:
        data = pickle.load(handle)
    folds = data["folds"]
    pairs = data["pairs"]

    print(f"loading MINT graph cache: {args.features}")
    mint_table = load_mint_graph_features(os.path.expanduser(args.features))
    print(f"cached pairs       : {len(mint_table)}")
    check_coverage(folds, mint_table)

    pockets = load_pockets(os.path.join(root, "Data", "gpcr_pockets.npz"))
    deeptmhmm = DeepTMHMMMaskLookup(pockets)

    # Cache graph builds per variant so shared arms do not rebuild twice.
    caches = {}
    rows = []
    global_gpcr_aps = {}

    for arm in arms:
        if arm == "mint_gnn_pocket":
            cache_key = "pocket"
            if cache_key not in caches:
                print("\nbuilding DeepTMHMM pocket-filtered MINT graphs...")
                caches[cache_key] = build_graph_cache(
                    pairs, mint_table, deeptmhmm, pocket_only=True
                )
        elif arm == "mint_gnn_shuffled":
            cache_key = "shuffled"
            if cache_key not in caches:
                print("\nbuilding donor-shuffled control MINT graphs...")
                caches[cache_key] = build_graph_cache(
                    pairs,
                    mint_table,
                    deeptmhmm,
                    pocket_only=False,
                    shuffle_seed=SHUFFLE_SEED,
                )
        else:
            cache_key = "full"
            if cache_key not in caches:
                print("\nbuilding Arpeggio + DeepTMHMM MINT graphs...")
                caches[cache_key] = build_graph_cache(
                    pairs, mint_table, deeptmhmm, pocket_only=False
                )

        graph_cache = caches[cache_key]
        print(f"\n=== arm: {arm} ===")
        arm_aps = {}
        for fold_id in range(len(folds)):
            row, gpcr_aps = run_fold(
                folds[fold_id],
                graph_cache,
                arm,
                device,
                fold_id,
                seeds,
                args.epochs,
            )
            rows.append(row)
            arm_aps.update(gpcr_aps)
        global_gpcr_aps[arm] = float(np.mean(list(arm_aps.values())))

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    wide = table.pivot(index="fold", columns="arm", values="test_map")
    wide_ens = table.pivot(index="fold", columns="arm", values="ens_map")

    print("\n=== summary ===")
    print(
        f"{'arm':<18s} {'mAP':>8s} {'sd':>8s} {'ens mAP':>8s} "
        f"{'65GPCR':>8s} {'AUROC':>8s}"
    )
    for arm in arms:
        part = table[table["arm"] == arm]
        print(
            f"{arm:<18s} {part['test_map'].mean():8.4f} "
            f"{part['test_map'].std():8.4f} {part['ens_map'].mean():8.4f} "
            f"{global_gpcr_aps[arm]:8.4f} {part['ens_auroc'].mean():8.4f}"
        )
    print(f"{'random':<18s} {RANDOM_MAP:8.4f}")
    print(f"{'deorphaNN':<18s} {DEORPHANN_MAP:8.4f}")

    print("\nper-fold test mAP (ensembled)")
    print(wide_ens.round(4).to_string())

    print("\n=== paired across the folds (single models) ===")
    compare(wide, "mint_gnn", "mint_gnn_shuffled")
    compare(wide, "mint_gnn", "mint_gnn_pocket")
    compare(wide, "mint_gnn", "mint_gnn_focal")

    print("\n=== paired across the folds (ensembled) ===")
    compare(wide_ens, "mint_gnn", "mint_gnn_shuffled")
    compare(wide_ens, "mint_gnn", "mint_gnn_pocket")
    compare(wide_ens, "mint_gnn", "mint_gnn_focal")


if __name__ == "__main__":
    main()
