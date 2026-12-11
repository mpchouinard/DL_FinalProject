"""Test peptide SMILES (ChemBERTa) + physicochemical descriptors alone and on AF2 confall.

Usage:
    python -u scripts/run_chem_experiment.py --seeds 9 --out chem_comparison_9seeds.csv
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch import nn

sys.path.insert(0, os.getcwd())

from src.cached_encoder import CachedEncoder
from src.chem_features import load_chem_features
from src.confidence_features import load_confidence_features
from src.mint_pairs import project_root
from src.node_features import load_node_features
from src.pair_feature_model import ConfidenceBuilder, EdgeFeatureBuilder, NodeFeatureBuilder
from src.pair_features import load_pair_features
from src.train_pooled import (
    focal_loss,
    iterate_batches,
    metrics_from_scores,
    sample_epoch_pairs,
    train_pairs_for,
    validation_for,
)

EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
NEGATIVES_PER_AGONIST = 10
GRAD_CLIP = 1.0
T_CRITICAL = 2.26
DEORPHANN_MAP = 0.45

ALL_ARMS = ("chemonly", "confall_base", "edges_chem", "confall_chem")


class ChemHybridModel(nn.Module):
    def __init__(self, arm, chem_dim, phys_dim, rec_dim=1280,
                 edge_dim=128, conf_dim=6, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.arm = arm
        use_edges = arm in ("confall_base", "edges_chem", "confall_chem")
        use_nodes = arm in ("confall_base", "confall_chem")
        use_conf = arm in ("confall_base", "confall_chem")
        use_chem = arm in ("chemonly", "edges_chem", "confall_chem")
        use_rec_seq = arm == "chemonly"

        readout = 0
        if use_rec_seq:
            self.rec_proj = nn.Sequential(
                nn.LayerNorm(rec_dim),
                nn.Linear(rec_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            readout += 128
        if use_edges:
            self.edge_proj = nn.Sequential(
                nn.LayerNorm(edge_dim),
                nn.Linear(edge_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            readout += 256
        if use_nodes:
            self.node_proj = nn.Sequential(
                nn.LayerNorm(4 * edge_dim),
                nn.Linear(4 * edge_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            readout += 128
        if use_conf:
            readout += conf_dim
        if use_chem:
            chem_proj_dim = 128 if arm == "chemonly" else 64
            phys_proj_dim = 32 if arm == "chemonly" else 16
            self.chem_proj = nn.Sequential(
                nn.LayerNorm(chem_dim),
                nn.Linear(chem_dim, chem_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.phys_proj = nn.Sequential(
                nn.LayerNorm(phys_dim),
                nn.Linear(phys_dim, phys_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            readout += chem_proj_dim + phys_proj_dim

        self.classifier = nn.Sequential(
            nn.Linear(readout, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, rec_pool=None, edge_values=None, edge_padding=None,
                node_values=None, conf_values=None, chem_values=None, phys_values=None):
        parts = []
        if self.arm == "chemonly":
            parts.append(self.rec_proj(rec_pool))
        if self.arm in ("confall_base", "edges_chem", "confall_chem"):
            h = self.edge_proj(edge_values)
            valid = (~edge_padding).unsqueeze(-1).float()
            mean_e = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            masked_h = h.masked_fill(edge_padding.unsqueeze(-1), -1e9)
            max_e = masked_h.max(dim=1).values
            has_any = (~edge_padding).any(dim=1, keepdim=True)
            max_e = max_e.masked_fill(~has_any, 0.0)
            parts.extend([mean_e, max_e])
        if self.arm in ("confall_base", "confall_chem"):
            parts.append(self.node_proj(node_values))
            parts.append(conf_values)
        if self.arm in ("chemonly", "edges_chem", "confall_chem"):
            parts.append(self.chem_proj(chem_values))
            parts.append(self.phys_proj(phys_values))
        return self.classifier(torch.cat(parts, dim=-1)).squeeze(-1)


class ChemFeatureBuilder:
    def __init__(self, chem_table, device="cpu"):
        self.chem_table = chem_table
        self.device = device
        sample_cb, sample_ph = next(iter(chem_table.values()))
        self.chem_dim = len(sample_cb)
        self.phys_dim = len(sample_ph)

    def build(self, peptide_names):
        cb = np.stack([self.chem_table[p][0] for p in peptide_names], axis=0)
        ph = np.stack([self.chem_table[p][1] for p in peptide_names], axis=0)
        return (
            torch.as_tensor(cb, dtype=torch.float32, device=self.device),
            torch.as_tensor(ph, dtype=torch.float32, device=self.device),
        )


def build_batch(arm, batch_df, rec_encoder, edge_builder, node_builder,
                conf_builder, chem_builder, device):
    rec_names = batch_df["GPCR name"].tolist()
    pep_names = batch_df["Peptide"].tolist()
    kwargs = {}
    if arm == "chemonly":
        res, lengths = rec_encoder("receptor", rec_names)
        idx = torch.arange(res.shape[1], device=device).unsqueeze(0)
        mask = (idx < lengths.unsqueeze(1)).unsqueeze(-1).float()
        kwargs["rec_pool"] = (res.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    if arm in ("confall_base", "edges_chem", "confall_chem"):
        ev, ep = edge_builder.build(rec_names, pep_names)
        kwargs["edge_values"] = ev
        kwargs["edge_padding"] = ep
    if arm in ("confall_base", "confall_chem"):
        kwargs["node_values"] = node_builder.build(rec_names, pep_names)
        kwargs["conf_values"] = conf_builder.build(rec_names, pep_names)
    if arm in ("chemonly", "edges_chem", "confall_chem"):
        cb, ph = chem_builder.build(pep_names)
        kwargs["chem_values"] = cb
        kwargs["phys_values"] = ph
    return kwargs


def score_dataframe(model, arm, df, rec_encoder, edge_builder, node_builder,
                    conf_builder, chem_builder, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in iterate_batches(df, BATCH_SIZE):
            kwargs = build_batch(
                arm, batch, rec_encoder, edge_builder, node_builder,
                conf_builder, chem_builder, device,
            )
            scores.append(model(**kwargs).cpu().numpy())
    return np.concatenate(scores)


def train_one_seed(arm, train_df, val_df, test_df, seed, rec_encoder,
                   edge_builder, node_builder, conf_builder, chem_builder, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ChemHybridModel(
        arm=arm,
        chem_dim=chem_builder.chem_dim,
        phys_dim=chem_builder.phys_dim,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed)

    best_val = -1.0
    best_state = None
    stale = 0

    for _epoch in range(EPOCHS):
        model.train()
        epoch_df = sample_epoch_pairs(train_df, NEGATIVES_PER_AGONIST, rng)
        for batch in iterate_batches(epoch_df, BATCH_SIZE):
            kwargs = build_batch(
                arm, batch, rec_encoder, edge_builder, node_builder,
                conf_builder, chem_builder, device,
            )
            targets = torch.as_tensor(batch["binds"].to_numpy(), dtype=torch.float32, device=device)
            opt.zero_grad()
            logits = model(**kwargs)
            loss = focal_loss(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        val_scores = score_dataframe(
            model, arm, val_df, rec_encoder, edge_builder,
            node_builder, conf_builder, chem_builder, device,
        )
        val_map = metrics_from_scores(val_df, val_scores)["map"]
        if val_map > best_val:
            best_val = val_map
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_scores = score_dataframe(
        model, arm, test_df, rec_encoder, edge_builder,
        node_builder, conf_builder, chem_builder, device,
    )
    return metrics_from_scores(test_df, test_scores), test_scores


def paired_report(wide, arm_a, arm_b):
    if arm_a not in wide.columns or arm_b not in wide.columns:
        return
    a = wide[arm_a].to_numpy()
    b = wide[arm_b].to_numpy()
    diff = a - b
    t_val, p_val = stats.ttest_rel(a, b)
    wins = int((diff > 0).sum())
    print(
        f"  {arm_a} vs {arm_b}: delta={diff.mean():+.4f}  "
        f"t={t_val:+.2f}  p={p_val:.4g}  wins={wins}/{len(diff)}",
        flush=True,
    )


def main():
    root = project_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", default=os.path.expanduser("~/deorphann/arpeggio"))
    parser.add_argument("--features", default=os.path.join(root, "embeddings", "pair_features.h5"))
    parser.add_argument("--nodes", default=os.path.join(root, "embeddings", "node_features.h5"))
    parser.add_argument("--confidence", default=os.path.join(root, "embeddings", "confidence_features.csv"))
    parser.add_argument("--chem", default=os.path.join(root, "embeddings", "peptide_chem.npz"))
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--seeds", type=int, default=9)
    parser.add_argument("--out", default="chem_comparison_9seeds.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(f"Unknown arm: {a}")

    with open(os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb") as handle:
        folds = pickle.load(handle)["folds"]

    rec_encoder = CachedEncoder("650M", device=device) if "chemonly" in arms else None
    edge_table = load_pair_features(args.features)
    node_table = load_node_features(args.nodes)
    conf_table = load_confidence_features(args.confidence)
    chem_table = load_chem_features(args.chem)

    edge_builder = EdgeFeatureBuilder(edge_table, device=device)
    node_builder = NodeFeatureBuilder(node_table, device=device)
    conf_builder = ConfidenceBuilder(conf_table, device=device)
    chem_builder = ChemFeatureBuilder(chem_table, device=device)

    rows = []
    for arm in arms:
        print(f"\n=== arm: {arm} ===", flush=True)
        for fold_id in range(len(folds)):
            t0 = time.time()
            train_df = train_pairs_for(folds, fold_id)
            val_df = validation_for(folds, fold_id)
            test_df = folds[fold_id]["test"]

            seed_maps, seed_aurocs, prob_list = [], [], []
            for seed in range(args.seeds):
                m, logits = train_one_seed(
                    arm, train_df, val_df, test_df, seed, rec_encoder,
                    edge_builder, node_builder, conf_builder, chem_builder, device,
                )
                seed_maps.append(m["map"])
                seed_aurocs.append(m["auroc"])
                prob_list.append(1.0 / (1.0 + np.exp(-logits)))

            ens_probs = np.mean(prob_list, axis=0)
            ens_map = float(metrics_from_scores(test_df, ens_probs)["map"])
            row = {
                "arm": arm,
                "fold": fold_id,
                "test_map": float(np.mean(seed_maps)),
                "test_map_sd": float(np.std(seed_maps)),
                "ens_map": ens_map,
                "test_auroc": float(np.mean(seed_aurocs)),
                "seconds": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(
                f"  {arm:<14s} fold {fold_id}  mAP {row['test_map']:.4f} (+-{row['test_map_sd']:.4f})  "
                f"ens {row['ens_map']:.4f}  auroc {row['test_auroc']:.4f}  ({row['seconds']:.0f}s)",
                flush=True,
            )

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}", flush=True)

    print("\n=== summary ===", flush=True)
    for arm in arms:
        sub = table[table["arm"] == arm]
        print(
            f"  {arm:<14s} mAP {sub['test_map'].mean():.4f} (+-{sub['test_map'].std():.4f})  "
            f"ens {sub['ens_map'].mean():.4f}  auroc {sub['test_auroc'].mean():.4f}",
            flush=True,
        )

    wide_map = table.pivot(index="fold", columns="arm", values="test_map")
    wide_ens = table.pivot(index="fold", columns="arm", values="ens_map")
    print("\nPaired comparisons (test_map):", flush=True)
    paired_report(wide_map, "confall_chem", "confall_base")
    paired_report(wide_map, "edges_chem", "confall_base")
    paired_report(wide_map, "chemonly", "confall_base")
    print("\nPaired comparisons (ens_map):", flush=True)
    paired_report(wide_ens, "confall_chem", "confall_base")
    paired_report(wide_ens, "edges_chem", "confall_base")


if __name__ == "__main__":
    main()
