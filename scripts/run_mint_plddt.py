# 10-fold experiment testing MINT + Arpeggio + DeepTMHMM GNN with AF2 pLDDT,
# 3D pocket geometry, and Arpeggio biophysical bond types.
#
#     python -u scripts/run_mint_plddt.py
#
# Uses the ALREADY-BUILT caches (zero re-extraction):
#   embeddings/mint_graph_features.h5  (from mint_graph_features.sh)
#   embeddings/pdb_bond_features.h5    (from pdb_bond_features.sh)
#
# Arms:
#   plddt_geom_only      22-d pLDDT + 3D pocket geometry + bond summary MLP
#                        (baseline with no MINT and no AF2 pair reps).
#   mint_gnn_norm        MINT + Arpeggio + DeepTMHMM GNN with normalized edges
#                        and direct edge pooling, NO pLDDT/PDB bonds.
#   mint_plddt_focal     MINT GNN + PDB bond types + pLDDT/3D geometry (focal
#                        loss, 8 train folds + HPT early stop).
#   mint_plddt_deorpha   Same MINT + pLDDT GNN under DeorphaNN's recipe (9 folds,
#                        1:4 negs, gpcrweight, label-smoothed CE, 29 epochs).
#   mint_plddt_shuffled  Control: donor-scrambled MINT node/edge embeddings +
#                        REAL pLDDT/geometry/bond features, isolating MINT's own
#                        marginal contribution above pLDDT.

import argparse
import gc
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

from src.mint_gnn import DeepTMHMMMaskLookup
from src.mint_graph_features import EDGE_DIM, load_mint_graph_features
from src.mint_pairs import pair_key, project_root
from src.mint_plddt_gnn import (
    MintPLDDTGNN,
    PLDDTGeomMLP,
    TOTAL_SCALAR_DIM,
    build_mint_plddt_cache,
    collate_mint_plddt_graphs,
)
from src.pdb_bond_features import (
    EDGE_BOND_DIM,
    SCALAR_DIM,
    SUMMARY_BOND_DIM,
    load_pdb_bond_features,
)
from src.pocket import load_pockets
from src.train_pooled import (
    focal_loss,
    metrics_from_scores,
    per_receptor_ap,
    sample_epoch_pairs,
    train_pairs_for,
    validation_for,
)

ALL_ARMS = (
    "plddt_geom_only",
    "mint_gnn_norm",
    "mint_plddt_focal",
    "mint_plddt_deorpha",
    "mint_plddt_shuffled",
)

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45
T_CRITICAL = 2.26
SHUFFLE_SEED = 1234
MAX_MISSING_PAIRS = 50

# Focal-loss harness (matches compare_pairfeat.py / compare_mint_gnn.py)
FOCAL_EPOCHS = 30
FOCAL_PATIENCE = 5
FOCAL_BATCH_SIZE = 32
FOCAL_LR = 3e-4
FOCAL_WEIGHT_DECAY = 0.1
FOCAL_NEG_RATIO = 10
FOCAL_GRAD_CLIP = 1.0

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
        print(f"Too many missing pairs in {label}. Stopping.")
        sys.exit(1)


def receptor_agonist_weights(train_df):
    counts = train_df.groupby("GPCR name")["binds"].sum()
    return {
        str(gpcr): 1.0 / float(max(int(cnt), 1))
        for gpcr, cnt in counts.items()
    }


def _pack_scalars(keys, scalars_table, summary_table, device):
    mat = np.zeros((len(keys), TOTAL_SCALAR_DIM), dtype=np.float32)
    for i, k in enumerate(keys):
        sc = scalars_table.get(k)
        if sc is not None:
            mat[i, :SCALAR_DIM] = sc
        sm = summary_table.get(k)
        if sm is not None:
            mat[i, SCALAR_DIM : SCALAR_DIM + SUMMARY_BOND_DIM] = sm
    return torch.as_tensor(mat, dtype=torch.float32, device=device)


def _fallback_graph(edge_dim):
    from src.mint_gnn import TOTAL_NODE_DIM

    return {
        "x": torch.zeros((1, TOTAL_NODE_DIM), dtype=torch.float32),
        "edge_index": torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.zeros((0, edge_dim), dtype=torch.float32),
        "inter_edges": torch.zeros((0, edge_dim), dtype=torch.float32),
    }


def iterate_arm_batches(
    pairs_df,
    graph_cache,
    scalars_table,
    summary_table,
    batch_size,
    shuffle,
    device,
    edge_dim=0,
    rng=None,
    weights=None,
):
    receptors = pairs_df["GPCR name"].to_numpy()
    peptides = pairs_df["Peptide"].to_numpy()
    labels = pairs_df["binds"].to_numpy().astype(np.int64)

    order = np.arange(len(pairs_df))
    if shuffle:
        rng.shuffle(order)

    fallback = _fallback_graph(edge_dim) if graph_cache is not None else None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        keys = [pair_key(str(receptors[i]), str(peptides[i])) for i in idx]
        y = torch.as_tensor(labels[idx], dtype=torch.long, device=device)
        sc = (
            _pack_scalars(keys, scalars_table, summary_table, device)
            if scalars_table is not None
            else None
        )
        graphs = (
            [graph_cache.get(k, fallback) for k in keys]
            if graph_cache is not None
            else None
        )
        w = (
            torch.as_tensor(
                [weights[str(receptors[i])] for i in idx],
                dtype=torch.float32,
                device=device,
            )
            if weights is not None
            else None
        )
        yield graphs, sc, y, w


@torch.no_grad()
def score_model(
    model,
    pairs_df,
    graph_cache,
    scalars_table,
    summary_table,
    device,
    edge_dim,
):
    model.eval()
    raw_scores = []
    probs = []
    for graphs, sc, _, _ in iterate_arm_batches(
        pairs_df,
        graph_cache,
        scalars_table,
        summary_table,
        256,
        shuffle=False,
        device=device,
        edge_dim=edge_dim,
    ):
        if isinstance(model, PLDDTGeomMLP):
            logits = model(sc)
        else:
            x, ei, ea, batch, ix, ib = collate_mint_plddt_graphs(
                graphs, device, edge_dim
            )
            logits = model(x, ei, ea, batch, ix, ib, scalar_values=sc)

        if getattr(model, "out_channels", 1) == 2:
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
            s = logits.float()[:, 1]
        else:
            s = logits.float().squeeze(-1)
            p = torch.sigmoid(s)
        raw_scores.append(s.cpu())
        probs.append(p.cpu())
    return torch.cat(raw_scores).numpy(), torch.cat(probs).numpy()


def make_model(arm):
    if arm == "plddt_geom_only":
        return PLDDTGeomMLP()
    if arm == "mint_gnn_norm":
        return MintPLDDTGNN(
            edge_dim=EDGE_DIM,
            scalar_dim=0,
            out_channels=1,
        )
    if arm in ("mint_plddt_focal", "mint_plddt_shuffled"):
        return MintPLDDTGNN(
            edge_dim=EDGE_DIM + EDGE_BOND_DIM,
            scalar_dim=TOTAL_SCALAR_DIM,
            out_channels=1,
        )
    if arm == "mint_plddt_deorpha":
        return MintPLDDTGNN(
            edge_dim=EDGE_DIM + EDGE_BOND_DIM,
            scalar_dim=TOTAL_SCALAR_DIM,
            out_channels=2,
        )
    raise ValueError("unknown arm: " + arm)


def train_focal(
    fold,
    arm,
    graph_cache,
    scalars_table,
    summary_table,
    device,
    edge_dim,
    seed,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = make_model(arm).to(device)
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
        for graphs, sc, y, _ in iterate_arm_batches(
            epoch_pairs,
            graph_cache,
            scalars_table,
            summary_table,
            FOCAL_BATCH_SIZE,
            shuffle=True,
            device=device,
            edge_dim=edge_dim,
            rng=rng,
        ):
            optimizer.zero_grad()
            if isinstance(model, PLDDTGeomMLP):
                logits = model(sc)
            else:
                x, ei, ea, batch, ix, ib = collate_mint_plddt_graphs(
                    graphs, device, edge_dim
                )
                logits = model(x, ei, ea, batch, ix, ib, scalar_values=sc)
            loss = focal_loss(logits, y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FOCAL_GRAD_CLIP)
            optimizer.step()

        val_scores, _ = score_model(
            model, val_pairs, graph_cache, scalars_table, summary_table, device, edge_dim
        )
        score = metrics_from_scores(val_pairs, val_scores)["map"]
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


def train_deorpha(
    fold,
    arm,
    graph_cache,
    scalars_table,
    summary_table,
    device,
    edge_dim,
    seed,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_full = train_pairs_for(fold, "train_full")
    weights = receptor_agonist_weights(train_full)

    model = make_model(arm).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=DEORPHA_LR, weight_decay=0.01
    )

    for epoch in range(DEORPHA_EPOCHS):
        epoch_pairs = sample_epoch_pairs(
            train_full, DEORPHA_NEG_RATIO, seed * 100 + epoch
        )
        model.train()
        for graphs, sc, y, w in iterate_arm_batches(
            epoch_pairs,
            graph_cache,
            scalars_table,
            summary_table,
            DEORPHA_BATCH_SIZE,
            shuffle=True,
            device=device,
            edge_dim=edge_dim,
            rng=rng,
            weights=weights,
        ):
            optimizer.zero_grad()
            x, ei, ea, batch, ix, ib = collate_mint_plddt_graphs(
                graphs, device, edge_dim
            )
            logits = model(x, ei, ea, batch, ix, ib, scalar_values=sc)
            loss_vec = F.cross_entropy(
                logits,
                y,
                label_smoothing=DEORPHA_LABEL_SMOOTHING,
                reduction="none",
            )
            loss = (loss_vec * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FOCAL_GRAD_CLIP)
            optimizer.step()

    return model


def run_fold(
    fold,
    arm,
    graph_cache,
    scalars_table,
    summary_table,
    device,
    edge_dim,
    fold_id,
    seeds,
):
    start = time.time()
    maps = []
    aurocs = []
    stacked = []
    test_df = fold["test"]

    for seed in seeds:
        if arm == "mint_plddt_deorpha":
            model = train_deorpha(
                fold,
                arm,
                graph_cache,
                scalars_table,
                summary_table,
                device,
                edge_dim,
                seed,
            )
        else:
            model = train_focal(
                fold,
                arm,
                graph_cache,
                scalars_table,
                summary_table,
                device,
                edge_dim,
                seed,
            )
        scores, probs = score_model(
            model,
            test_df,
            graph_cache,
            scalars_table,
            summary_table,
            device,
            edge_dim,
        )
        m = metrics_from_scores(test_df, scores)
        maps.append(m["map"])
        aurocs.append(m["auroc"])
        stacked.append(probs)

    ens_probs = np.mean(np.stack(stacked, axis=0), axis=0)
    ens_m = metrics_from_scores(test_df, ens_probs)
    gpcr_aps = per_receptor_ap(test_df, ens_probs)

    row = {
        "arm": arm,
        "fold": fold_id,
        "test_map": float(np.mean(maps)),
        "test_map_sd": float(np.std(maps, ddof=1)) if len(maps) > 1 else 0.0,
        "test_auroc": float(np.mean(aurocs)),
        "ens_map": float(ens_m["map"]),
        "ens_auroc": float(ens_m["auroc"]),
        "seconds": round(time.time() - start, 1),
    }
    print(
        f"  {arm:<20s} fold {fold_id}  mAP {row['test_map']:.4f} "
        f"(+-{row['test_map_sd']:.4f})  ens {row['ens_map']:.4f}  "
        f"auroc {row['ens_auroc']:.4f}  ({row['seconds']:.0f}s)",
        flush=True,
    )
    return row, gpcr_aps


def compare(wide, left, right):
    if left not in wide.columns or right not in wide.columns:
        return
    diffs = (wide[left] - wide[right]).to_numpy()
    t_val, p_val = stats.ttest_rel(wide[left], wide[right])
    wins = int((diffs > 0).sum())
    det = T_CRITICAL * diffs.std(ddof=1) / np.sqrt(len(diffs))
    print(
        f"{left:<20s} vs {right:<20s} delta {diffs.mean():+.4f}  "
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
        raise ValueError("no arms specified")
    return arms


def main():
    root = project_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mint-cache",
        default=os.path.join(root, "embeddings", "mint_graph_features.h5"),
    )
    parser.add_argument(
        "--pdb-bonds",
        default=os.path.join(root, "embeddings", "pdb_bond_features.h5"),
    )
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--seeds", type=int, default=9)
    parser.add_argument("--out", default="mint_plddt_comparison.csv")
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

    print(f"loading MINT cache : {args.mint_cache}")
    mint_table = load_mint_graph_features(os.path.expanduser(args.mint_cache))
    check_coverage(folds, mint_table, "mint_graph")

    print(f"loading PDB cache  : {args.pdb_bonds}")
    scalars_table, summary_table, bond_table = load_pdb_bond_features(
        os.path.expanduser(args.pdb_bonds)
    )
    check_coverage(folds, scalars_table, "pdb_bonds")

    pockets = load_pockets(os.path.join(root, "Data", "gpcr_pockets.npz"))
    deeptmhmm = DeepTMHMMMaskLookup(pockets)

    caches = {}
    rows = []
    global_gpcr_aps = {}

    for arm in arms:
        if arm == "plddt_geom_only":
            graph_cache = None
            sc_tab = scalars_table
            sm_tab = summary_table
            edge_dim = 0
        elif arm == "mint_gnn_norm":
            if "mint_only" not in caches:
                caches.clear()
                gc.collect()
                print("\nbuilding normalized MINT-only graphs...")
                caches["mint_only"] = build_mint_plddt_cache(
                    pairs, mint_table, deeptmhmm, use_bonds=False
                )
            graph_cache = caches["mint_only"]
            sc_tab = None
            sm_tab = None
            edge_dim = EDGE_DIM
        elif arm == "mint_plddt_shuffled":
            if "shuffled" not in caches:
                caches.clear()
                gc.collect()
                print("\nbuilding shuffled MINT + real bond/pLDDT graphs...")
                caches["shuffled"] = build_mint_plddt_cache(
                    pairs,
                    mint_table,
                    deeptmhmm,
                    bond_table=bond_table,
                    use_bonds=True,
                    shuffle_seed=SHUFFLE_SEED,
                )
            graph_cache = caches["shuffled"]
            sc_tab = scalars_table
            sm_tab = summary_table
            edge_dim = EDGE_DIM + EDGE_BOND_DIM
        else:
            if "full" not in caches:
                caches.clear()
                gc.collect()
                print("\nbuilding MINT + PDB bond graphs...")
                caches["full"] = build_mint_plddt_cache(
                    pairs,
                    mint_table,
                    deeptmhmm,
                    bond_table=bond_table,
                    use_bonds=True,
                )
            graph_cache = caches["full"]
            sc_tab = scalars_table
            sm_tab = summary_table
            edge_dim = EDGE_DIM + EDGE_BOND_DIM

        print(f"\n=== arm: {arm} ===", flush=True)
        arm_aps = {}
        for fold_id, fold in enumerate(folds):
            row, gpcr_aps = run_fold(
                fold,
                arm,
                graph_cache,
                sc_tab,
                sm_tab,
                device,
                edge_dim,
                fold_id,
                seeds,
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
        f"{'arm':<20s} {'mAP':>8s} {'sd':>8s} {'ens mAP':>8s} "
        f"{'65GPCR':>8s} {'AUROC':>8s}"
    )
    for arm in arms:
        part = table[table["arm"] == arm]
        print(
            f"{arm:<20s} {part['test_map'].mean():8.4f} "
            f"{part['test_map'].std():8.4f} {part['ens_map'].mean():8.4f} "
            f"{global_gpcr_aps[arm]:8.4f} {part['ens_auroc'].mean():8.4f}"
        )
    print(f"{'random':<20s} {RANDOM_MAP:8.4f}")
    print(f"{'deorphaNN':<20s} {DEORPHANN_MAP:8.4f}")

    print("\nper-fold test mAP (ensembled)")
    print(wide_ens.round(4).to_string())

    print("\n=== paired across the folds (single models) ===")
    compare(wide, "mint_plddt_focal", "plddt_geom_only")
    compare(wide, "mint_plddt_focal", "mint_plddt_shuffled")
    compare(wide, "mint_plddt_focal", "mint_gnn_norm")
    compare(wide, "mint_gnn_norm", "plddt_geom_only")
    compare(wide, "mint_plddt_deorpha", "plddt_geom_only")

    print("\n=== paired across the folds (ensembled) ===")
    compare(wide_ens, "mint_plddt_focal", "plddt_geom_only")
    compare(wide_ens, "mint_plddt_focal", "mint_plddt_shuffled")
    compare(wide_ens, "mint_plddt_focal", "mint_gnn_norm")
    compare(wide_ens, "mint_gnn_norm", "plddt_geom_only")
    compare(wide_ens, "mint_plddt_deorpha", "plddt_geom_only")


if __name__ == "__main__":
    main()
