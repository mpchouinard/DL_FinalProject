# Overnight 10-fold experiment combining AF2 pair representations with:
#   1. 3D DeepTMHMM pocket geometry + pLDDT confidence scalars
#   2. Multi-head edge-attention architecture + DeorphaNN gpcrweight training
#   3. Per-edge + summary Arpeggio biophysical bond-type features
#   4. Histogram GBDT + Neural late-fusion ensemble
#
#     python -u scripts/run_af2_overnight.py --contacts ~/deorphann/arpeggio
#
# Saves per-fold metrics to af2_overnight_9seeds.csv and prints paired
# t-tests against the nodefeat baseline (0.4204 single-seed in prior run).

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
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.getcwd())

from src.af2_hybrid_models import (
    AF2HybridNet,
    HybridEdgeBuilder,
    ScalarFeatureBuilder,
    build_tabular_matrix,
)
from src.arpeggio_graphs import load_contacts
from src.mint_pairs import pair_key, project_root
from src.node_features import load_node_features
from src.pair_feature_model import NodeFeatureBuilder, PairFeatureModel
from src.pair_features import load_pair_features
from src.pdb_bond_features import load_pdb_bond_features
from src.train_pooled import (
    focal_loss,
    iterate_batches,
    metrics_from_scores,
    per_receptor_ap,
    sample_epoch_pairs,
    train_pairs_for,
    validation_for,
)

ALL_ARMS = (
    "nodefeat_base",
    "af2_geom_conf",
    "af2_bonds_attn",
    "af2_bonds_deorpha",
    "af2_gbdt",
    "af2_hybrid_ens",
)

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45
T_CRITICAL = 2.26
MAX_MISSING_PAIRS = 50

# Standard focal-loss harness (matches compare_pairfeat.py)
EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
NEGATIVES_PER_AGONIST = 10
GRAD_CLIP = 1.0

# DeorphaNN gpcrweight recipe
DEORPHA_EPOCHS = 29
DEORPHA_BATCH_SIZE = 64
DEORPHA_LR = 5e-4
DEORPHA_NEG_RATIO = 4
DEORPHA_LABEL_SMOOTHING = 0.5


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def check_coverage(folds, table, label):
    needed = set()
    for fold in folds:
        for split in ("train", "hyperparameter_tuning", "test"):
            if split not in fold:
                continue
            part = fold[split]
            for r, p in zip(part["GPCR name"], part["Peptide"]):
                needed.add(pair_key(r, p))
    missing = len(needed) - sum(1 for k in needed if k in table)
    print(f"{label:<14s} needed={len(needed)}  missing={missing}")
    if missing > MAX_MISSING_PAIRS:
        print(f"Too many missing pairs in {label}. Extraction incomplete.")
        sys.exit(1)


def receptor_agonist_weights(train_df):
    counts = train_df.groupby("GPCR name")["binds"].sum()
    return {
        str(gpcr): 1.0 / float(max(int(cnt), 1))
        for gpcr, cnt in counts.items()
    }


def _forward_batch(model, edge_builder, node_builder, scalar_builder, recs, peps):
    edge_values, edge_padding = edge_builder.build(recs, peps)
    node_values = node_builder.build(recs, peps)
    if isinstance(model, PairFeatureModel):
        return model(
            edge_values=edge_values,
            edge_padding=edge_padding,
            node_values=node_values,
        )
    scalar_values = (
        scalar_builder.build(recs, peps) if scalar_builder is not None else None
    )
    return model(
        edge_values=edge_values,
        edge_padding=edge_padding,
        node_values=node_values,
        scalar_values=scalar_values,
    )


@torch.no_grad()
def score_neural(model, edge_builder, node_builder, scalar_builder, pairs_df):
    model.eval()
    raw_scores = []
    probs = []
    for recs, peps, _ in iterate_batches(pairs_df, 256, shuffle=False):
        logits = _forward_batch(
            model, edge_builder, node_builder, scalar_builder, recs, peps
        )
        if getattr(model, "out_channels", 1) == 2:
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
            s = logits.float()[:, 1]
        else:
            s = logits.float().squeeze(-1)
            p = torch.sigmoid(s)
        raw_scores.append(s.cpu())
        probs.append(p.cpu())
    return torch.cat(raw_scores).numpy(), torch.cat(probs).numpy()


def make_neural_arm(arm, edge_table, bond_table, scalars_table, summary_table, node_table, device):
    if arm == "nodefeat_base":
        edge_builder = HybridEdgeBuilder(edge_table, device=device, use_bonds=False)
        node_builder = NodeFeatureBuilder(node_table, device=device)
        scalar_builder = None
        factory = lambda: PairFeatureModel(mode="nodefeat")
        return factory, edge_builder, node_builder, scalar_builder, "focal"

    if arm == "af2_geom_conf":
        edge_builder = HybridEdgeBuilder(edge_table, device=device, use_bonds=False)
        node_builder = NodeFeatureBuilder(node_table, device=device)
        scalar_builder = ScalarFeatureBuilder(
            scalars_table=scalars_table,
            device=device,
            use_scalars=True,
            use_bond_summary=False,
        )
        factory = lambda: AF2HybridNet(
            edge_dim=edge_builder.edge_dim,
            scalar_dim=scalar_builder.dim,
            use_multihead_pool=False,
            out_channels=1,
        )
        return factory, edge_builder, node_builder, scalar_builder, "focal"

    if arm in ("af2_bonds_attn", "af2_bonds_deorpha"):
        edge_builder = HybridEdgeBuilder(
            edge_table, bond_table=bond_table, device=device, use_bonds=True
        )
        node_builder = NodeFeatureBuilder(node_table, device=device)
        scalar_builder = ScalarFeatureBuilder(
            scalars_table=scalars_table,
            summary_table=summary_table,
            device=device,
            use_scalars=True,
            use_bond_summary=True,
        )
        regime = "deorpha" if arm == "af2_bonds_deorpha" else "focal"
        out_c = 2 if regime == "deorpha" else 1
        factory = lambda oc=out_c: AF2HybridNet(
            edge_dim=edge_builder.edge_dim,
            scalar_dim=scalar_builder.dim,
            use_multihead_pool=True,
            out_channels=oc,
        )
        return factory, edge_builder, node_builder, scalar_builder, regime

    raise ValueError("not a neural arm: " + arm)


def train_neural_focal(fold, factory, edge_b, node_b, scalar_b, device, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = factory().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_score = -1.0
    best_epoch = -1
    best_weights = None

    for epoch in range(EPOCHS):
        epoch_pairs = sample_epoch_pairs(
            train_pairs, NEGATIVES_PER_AGONIST, seed + epoch
        )
        model.train()
        for recs, peps, labels in iterate_batches(
            epoch_pairs, BATCH_SIZE, shuffle=True, generator=gen
        ):
            optimizer.zero_grad()
            logits = _forward_batch(model, edge_b, node_b, scalar_b, recs, peps)
            loss = focal_loss(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        val_scores, _ = score_neural(model, edge_b, node_b, scalar_b, val_pairs)
        score = metrics_from_scores(val_pairs, val_scores)["map"]
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


def train_neural_deorpha(fold, factory, edge_b, node_b, scalar_b, device, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    train_full = train_pairs_for(fold, "train_full")
    weights_map = receptor_agonist_weights(train_full)

    model = factory().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=DEORPHA_LR, weight_decay=0.01
    )

    for epoch in range(DEORPHA_EPOCHS):
        epoch_pairs = sample_epoch_pairs(
            train_full, DEORPHA_NEG_RATIO, seed * 100 + epoch
        )
        model.train()
        for recs, peps, labels in iterate_batches(
            epoch_pairs, DEORPHA_BATCH_SIZE, shuffle=True, generator=gen
        ):
            w = torch.as_tensor(
                [weights_map[r] for r in recs],
                dtype=torch.float32,
                device=device,
            )
            optimizer.zero_grad()
            logits = _forward_batch(model, edge_b, node_b, scalar_b, recs, peps)
            loss_vec = F.cross_entropy(
                logits,
                labels.long().to(device),
                label_smoothing=DEORPHA_LABEL_SMOOTHING,
                reduction="none",
            )
            loss = (loss_vec * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

    return model


def train_gbdt_fold(fold, tab_matrix, key_to_row, seed):
    train_full = train_pairs_for(fold, "train_full")
    # Subsample 1:10 negatives per seed for diverse GBDT bagging + fast training.
    sampled = sample_epoch_pairs(train_full, 10, seed)
    weights_map = receptor_agonist_weights(train_full)

    rows = [
        key_to_row[pair_key(str(r), str(p))]
        for r, p in zip(sampled["GPCR name"], sampled["Peptide"])
    ]
    x_train = tab_matrix[rows]
    y_train = sampled["binds"].to_numpy().astype(int)
    w_train = np.asarray(
        [weights_map[str(r)] for r in sampled["GPCR name"]], dtype=np.float32
    )

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    clf.fit(x_train, y_train, sample_weight=w_train)

    test_df = fold["test"]
    test_rows = [
        key_to_row[pair_key(str(r), str(p))]
        for r, p in zip(test_df["GPCR name"], test_df["Peptide"])
    ]
    probs = clf.predict_proba(tab_matrix[test_rows])[:, 1]
    return probs


def summarize_fold(arm, fold_id, test_df, maps, aurocs, stacked_probs, elapsed):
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
        "seconds": round(elapsed, 1),
    }
    print(
        f"  {arm:<18s} fold {fold_id}  mAP {row['test_map']:.4f} "
        f"(+-{row['test_map_sd']:.4f})  ens {row['ens_map']:.4f}  "
        f"auroc {row['ens_auroc']:.4f}  ({row['seconds']:.0f}s)",
        flush=True,
    )
    return row, ens_probs, gpcr_aps


def compare(wide, left, right):
    if left not in wide.columns or right not in wide.columns:
        return
    diffs = (wide[left] - wide[right]).to_numpy()
    t_val, p_val = stats.ttest_rel(wide[left], wide[right])
    wins = int((diffs > 0).sum())
    det = T_CRITICAL * diffs.std(ddof=1) / np.sqrt(len(diffs))
    print(
        f"{left:<18s} vs {right:<18s} delta {diffs.mean():+.4f}  "
        f"t {t_val:+.2f}  p {p_val:.4f}  | {wins}/{len(diffs)} wins | "
        f"could detect {det:.4f}"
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
        raise ValueError("no arms given")
    return arms


def main():
    root = project_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True)
    parser.add_argument(
        "--features",
        default=os.path.join(root, "embeddings", "pair_features.h5"),
    )
    parser.add_argument(
        "--nodes",
        default=os.path.join(root, "embeddings", "node_features.h5"),
    )
    parser.add_argument(
        "--pdb-bonds",
        default=os.path.join(root, "embeddings", "pdb_bond_features.h5"),
    )
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--seeds", type=int, default=9)
    parser.add_argument("--out", default="af2_overnight_9seeds.csv")
    args = parser.parse_args()

    arms = parse_arms(args.arms)
    seeds = list(range(args.seeds))
    device = pick_device()
    print("device:", device)

    with open(
        os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb"
    ) as handle:
        data = pickle.load(handle)
    folds = data["folds"]
    pairs = data["pairs"]

    _, _, dropped = load_contacts(
        os.path.expanduser(args.contacts),
        data["gpcr_seqs"],
        data["peptide_seqs"],
    )
    if dropped > 0:
        raise RuntimeError(f"contacts dropped {dropped} edges")

    print("loading AF2 edge, node, and PDB bond/geometry caches...")
    edge_table = load_pair_features(os.path.expanduser(args.features))
    node_table = load_node_features(os.path.expanduser(args.nodes))
    scalars_table, summary_table, bond_table = load_pdb_bond_features(
        os.path.expanduser(args.pdb_bonds)
    )
    check_coverage(folds, edge_table, "edges")
    check_coverage(folds, node_table, "nodes")
    check_coverage(folds, scalars_table, "pdb_bonds")

    tab_matrix = None
    key_to_row = None
    if "af2_gbdt" in arms:
        print("building 1046-d tabular matrix for GBDT...")
        tab_matrix = build_tabular_matrix(
            pairs,
            edge_table,
            node_table,
            scalars_table=scalars_table,
            summary_table=summary_table,
            edge_bonds_table=bond_table,
        )
        key_to_row = {
            pair_key(str(r), str(p)): idx
            for idx, (r, p) in enumerate(zip(pairs["GPCR name"], pairs["Peptide"]))
        }

    rows = []
    fold_probs = {}  # (arm, fold_id) -> np.ndarray
    global_gpcr_aps = {}

    for arm in arms:
        if arm == "af2_hybrid_ens":
            continue
        print(f"\n=== arm: {arm} ===", flush=True)
        arm_aps = {}
        for fold_id, fold in enumerate(folds):
            start = time.time()
            test_df = fold["test"]
            maps = []
            aurocs = []
            stacked = []

            if arm == "af2_gbdt":
                for seed in seeds:
                    probs = train_gbdt_fold(fold, tab_matrix, key_to_row, seed)
                    m = metrics_from_scores(test_df, probs)
                    maps.append(m["map"])
                    aurocs.append(m["auroc"])
                    stacked.append(probs)
            else:
                factory, edge_b, node_b, scalar_b, regime = make_neural_arm(
                    arm,
                    edge_table,
                    bond_table,
                    scalars_table,
                    summary_table,
                    node_table,
                    device,
                )
                for seed in seeds:
                    if regime == "deorpha":
                        model = train_neural_deorpha(
                            fold, factory, edge_b, node_b, scalar_b, device, seed
                        )
                    else:
                        model = train_neural_focal(
                            fold, factory, edge_b, node_b, scalar_b, device, seed
                        )
                    scores, probs = score_neural(
                        model, edge_b, node_b, scalar_b, test_df
                    )
                    m = metrics_from_scores(test_df, scores)
                    maps.append(m["map"])
                    aurocs.append(m["auroc"])
                    stacked.append(probs)

            row, ens_probs, gpcr_aps = summarize_fold(
                arm,
                fold_id,
                test_df,
                maps,
                aurocs,
                stacked,
                time.time() - start,
            )
            rows.append(row)
            fold_probs[(arm, fold_id)] = ens_probs
            arm_aps.update(gpcr_aps)
        global_gpcr_aps[arm] = float(np.mean(list(arm_aps.values())))

    if "af2_hybrid_ens" in arms:
        sources = [
            a
            for a in ("af2_bonds_attn", "af2_bonds_deorpha", "af2_gbdt")
            if a in arms
        ]
        if len(sources) >= 2:
            print(f"\n=== arm: af2_hybrid_ens ({' + '.join(sources)}) ===", flush=True)
            arm_aps = {}
            for fold_id, fold in enumerate(folds):
                test_df = fold["test"]
                parts = [fold_probs[(src, fold_id)] for src in sources]
                blended = np.mean(np.stack(parts, axis=0), axis=0)
                m = metrics_from_scores(test_df, blended)
                gpcr_aps = per_receptor_ap(test_df, blended)
                arm_aps.update(gpcr_aps)
                row = {
                    "arm": "af2_hybrid_ens",
                    "fold": fold_id,
                    "test_map": float(m["map"]),
                    "test_map_sd": 0.0,
                    "test_auroc": float(m["auroc"]),
                    "ens_map": float(m["map"]),
                    "ens_auroc": float(m["auroc"]),
                    "seconds": 0.0,
                }
                rows.append(row)
                print(
                    f"  {'af2_hybrid_ens':<18s} fold {fold_id}  ens {row['ens_map']:.4f}  "
                    f"auroc {row['ens_auroc']:.4f}",
                    flush=True,
                )
            global_gpcr_aps["af2_hybrid_ens"] = float(
                np.mean(list(arm_aps.values()))
            )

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
        if arm not in wide.columns:
            continue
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

    print("\n=== paired across the folds (ensembled) ===")
    for left in (
        "af2_geom_conf",
        "af2_bonds_attn",
        "af2_bonds_deorpha",
        "af2_gbdt",
        "af2_hybrid_ens",
    ):
        compare(wide_ens, left, "nodefeat_base")
    compare(wide_ens, "af2_hybrid_ens", "af2_bonds_deorpha")
    compare(wide_ens, "af2_bonds_attn", "af2_geom_conf")


if __name__ == "__main__":
    main()
