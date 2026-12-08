# DeorphaNN pair representation edge features vs open attention.
#
#     python scripts/compare_pairfeat.py \
#         --contacts ~/deorphann/arpeggio \
#         --features embeddings/pair_features.h5
#
# Three arms on the same ten folds every other comparison in this
# project used. The default of three seeds matches those runs, so the
# numbers sit next to the earlier ones without any adjustment. Raise
# --seeds to tighten the paired test at the cost of wall clock.
#
#   edgesonly  pooled AlphaFold pair vectors at the contact positions,
#              no sequence at all
#   pairfeat   contact masked attention over ESM-2 plus those vectors
#   open       open attention over ESM-2, the 0.1360 control
#
# Read the open arm first. If it does not come back near 0.1360 then
# something in the harness changed and the other two numbers mean
# nothing yet.

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.arpeggio_graphs import load_contacts
from src.cached_encoder import CachedEncoder
from src.contact_attention import ContactMaskBuilder
from src.mint_pairs import pair_key, project_root
from src.pair_feature_model import EdgeFeatureBuilder, PairFeatureModel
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
DEFAULT_SEEDS = 3
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
NEGATIVES_PER_AGONIST = 10
GRAD_CLIP = 1.0

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45

# t value for 95 percent confidence with 9 degrees of freedom.
# t value for 95 percent confidence with 9 degrees of freedom. The
# paired test runs across the ten folds whatever the seed count, so
# this does not change with --seeds. Extra seeds tighten each fold's
# mean instead, which shrinks the spread of the differences and so
# lowers the smallest effect the test can resolve.
T_CRITICAL = 2.26

ARMS = ["edgesonly", "pairfeat", "open"]

# A whole receptor is 339 pairs. Anything at or under this is scattered
# gaps in DeorphaNN's archive, anything above it is a partial run.
MAX_MISSING_PAIRS = 50
MAX_MISSING_SHOWN = 10


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Refuses to train on a half built cache. A missing receptor would
# otherwise train happily on zero vectors and look like a null result.
# Refuses to train on a half built cache, but tolerates the handful of
# pairs DeorphaNN simply never published. A whole receptor missing is
# 339 pairs and means the extraction stopped early, which would train
# happily on zero vectors and manufacture a false null. A few scattered
# pairs are gaps in their archive: the Arpeggio contacts list the pair
# but interaction.h5 has no dataset for it. Those get a zero descriptor,
# which is what an absent interface should look like anyway.
def check_coverage(folds, table):
    needed = {}
    for fold in folds:
        for part in ("train", "test"):
            if part not in fold:
                continue
            pairs = fold[part]
            receptors = pairs["GPCR name"].to_numpy()
            peptides = pairs["Peptide"].to_numpy()
            binds = pairs["binds"].to_numpy()
            for row in range(len(pairs)):
                key = pair_key(receptors[row], peptides[row])
                needed[key] = bool(binds[row])

    absent = []
    absent_agonists = 0
    for key in needed:
        if key not in table:
            absent.append(key)
            if needed[key]:
                absent_agonists = absent_agonists + 1

    print("fold pairs needed  : " + str(len(needed)))
    print("in the cache       : " + str(len(needed) - len(absent)))

    if len(absent) == 0:
        return

    print("")
    print("missing from cache : " + str(len(absent))
          + "  (%.3f percent)" % (100.0 * len(absent) / len(needed)))
    print("  of those agonists: " + str(absent_agonists))

    for key in sorted(absent)[:MAX_MISSING_SHOWN]:
        receptor_name, peptide_name = key.split(chr(0))
        label = "agonist" if needed[key] else "negative"
        print("  " + receptor_name + "  " + peptide_name + "  " + label)

    if len(absent) > MAX_MISSING_SHOWN:
        print("  ... and " + str(len(absent) - MAX_MISSING_SHOWN) + " more")

    if len(absent) > MAX_MISSING_PAIRS:
        print("")
        print("That is too many to be archive gaps. The extraction stopped")
        print("early. Check squeue, then resubmit scripts/pair_features.sh")
        print("to carry on from the last finished receptor.")
        sys.exit(1)

    print("")
    print("Few enough to be gaps in DeorphaNN's archive rather than a")
    print("partial extraction. Those pairs train on a zero edge")
    print("descriptor. Carrying on. Say so in the writeup.")


# One forward pass. Builds only the inputs this arm actually needs.
def run_batch(model, encoder, mask_builder, edge_builder,
              receptor_names, peptide_names):
    receptor_residues = None
    peptide_residues = None
    receptor_lengths = None
    peptide_lengths = None
    mask = None
    edge_values = None
    edge_padding = None

    if model.use_sequence:
        receptor_residues, receptor_lengths = encoder("receptor", receptor_names)
        peptide_residues, peptide_lengths = encoder("peptide", peptide_names)

        if model.use_contacts:
            mask = mask_builder.build(
                receptor_names,
                peptide_names,
                peptide_residues.size(1),
                receptor_residues.size(1),
            )

    if model.use_edges:
        edge_values, edge_padding = edge_builder.build(receptor_names, peptide_names)

    return model(
        receptor_residues=receptor_residues,
        peptide_residues=peptide_residues,
        receptor_lengths=receptor_lengths,
        peptide_lengths=peptide_lengths,
        contact_mask=mask,
        edge_values=edge_values,
        edge_padding=edge_padding,
    )


@torch.no_grad()
def score_pairs(model, encoder, mask_builder, edge_builder, pairs, batch_size=256):
    model.eval()
    scores = []
    for receptor_names, peptide_names, _ in iterate_batches(
            pairs, batch_size, shuffle=False):
        logits = run_batch(model, encoder, mask_builder, edge_builder,
                           receptor_names, peptide_names)
        scores.append(logits.float().cpu())
    return torch.cat(scores).numpy()


def evaluate(model, encoder, mask_builder, edge_builder, pairs):
    scores = score_pairs(model, encoder, mask_builder, edge_builder, pairs)
    return metrics_from_scores(pairs, scores)


# Trains one fold once. Keeps the best epoch by validation mAP.
def train_fold(fold, encoder, mask_builder, edge_builder, mode, device, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = PairFeatureModel(mode=mode).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_score = -1.0
    best_epoch = -1
    best_weights = None

    for epoch in range(EPOCHS):
        epoch_pairs = sample_epoch_pairs(
            train_pairs, NEGATIVES_PER_AGONIST, seed + epoch)

        model.train()
        for receptor_names, peptide_names, labels in iterate_batches(
                epoch_pairs, BATCH_SIZE, shuffle=True, generator=generator):
            optimizer.zero_grad()
            logits = run_batch(model, encoder, mask_builder, edge_builder,
                               receptor_names, peptide_names)
            loss = focal_loss(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        validation = evaluate(model, encoder, mask_builder, edge_builder, val_pairs)
        score = validation["map"]

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {}
            for name in model.state_dict():
                best_weights[name] = model.state_dict()[name].detach().cpu().clone()
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


# Trains one fold a few times and averages the test scores.
def run_fold(fold, encoder, mask_builder, edge_builder, mode, device, fold_id, seeds):
    start = time.time()
    maps = []
    aurocs = []

    for seed in seeds:
        model = train_fold(fold, encoder, mask_builder, edge_builder,
                           mode, device, seed)
        test = evaluate(model, encoder, mask_builder, edge_builder, fold["test"])
        maps.append(test["map"])
        aurocs.append(test["auroc"])

    row = {
        "arm": mode,
        "fold": fold_id,
        "test_map": float(np.mean(maps)),
        "test_map_sd": float(np.std(maps, ddof=1)),
        "test_auroc": float(np.mean(aurocs)),
        "seconds": round(time.time() - start, 1),
    }
    print("  %-10s fold %d  mAP %.4f (+-%.4f)  auroc %.4f  (%.0fs)"
          % (mode, fold_id, row["test_map"], row["test_map_sd"],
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

    print("%-10s vs %-10s delta %+.4f  t %+.2f  p %.3f  | %d/%d wins | could detect %.4f"
          % (left, right, differences.mean(), t_value, p_value,
             wins, len(differences), detectable))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    parser.add_argument("--features", default="embeddings/pair_features.h5",
                        help="cache built by src.pair_features")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help="seeds per fold, more tightens the paired test")
    parser.add_argument("--out", default="pairfeat_comparison.csv",
                        help="where to write the per fold table")
    args = parser.parse_args()

    seeds = list(range(args.seeds))

    root = project_root()
    device = pick_device()
    print("device: " + device)

    with open(os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb") as handle:
        data = pickle.load(handle)
    folds = data["folds"]

    contacts, total_edges, dropped = load_contacts(
        os.path.expanduser(args.contacts), data["gpcr_seqs"], data["peptide_seqs"])

    if dropped > 0:
        print("contacts did not convert cleanly, stopping")
        sys.exit(1)

    features_path = os.path.expanduser(args.features)
    if not os.path.exists(features_path):
        print("no feature cache at " + features_path)
        print("Build it first with sbatch scripts/pair_features.sh")
        sys.exit(1)

    print("loading the edge feature cache")
    table = load_pair_features(features_path)

    edge_total = 0
    for key in table:
        edge_total = edge_total + len(table[key][0])

    print("cached pairs       : " + str(len(table)))
    print("cached edges       : " + str(edge_total))
    print("arpeggio edges     : " + str(total_edges))

    if edge_total != total_edges:
        shortfall = total_edges - edge_total
        print("shortfall          : " + str(shortfall)
              + "  (%.3f percent)" % (100.0 * abs(shortfall) / total_edges))
        print("")
        print("The cache holds fewer edges than Arpeggio lists. A small")
        print("gap matches the pairs named below. A large one means the")
        print("extraction stopped early.")

    check_coverage(folds, table)

    print("")
    print(str(len(folds)) + " folds, " + str(len(contacts)) + " pairs with contacts")
    print("seeds per fold     : " + str(len(seeds)))
    print("writing            : " + args.out)

    encoder = CachedEncoder("650M", device=device)
    mask_builder = ContactMaskBuilder(contacts, device=device)
    edge_builder = EdgeFeatureBuilder(table, device=device)

    rows = []
    for mode in ARMS:
        print("")
        print("=== arm: " + mode + " ===", flush=True)
        for fold_id in range(len(folds)):
            rows.append(run_fold(folds[fold_id], encoder, mask_builder,
                                 edge_builder, mode, device, fold_id, seeds))

    table_out = pd.DataFrame(rows)
    table_out.to_csv(args.out, index=False)
    wide = table_out.pivot(index="fold", columns="arm", values="test_map")

    print("")
    print("=== summary ===")
    for mode in ARMS:
        part = table_out[table_out["arm"] == mode]
        print("%-10s mAP %.4f +- %.4f | AUROC %.4f"
              % (mode, part["test_map"].mean(), part["test_map"].std(),
                 part["test_auroc"].mean()))
    print("%-10s mAP %.4f" % ("random", RANDOM_MAP))
    print("%-10s mAP %.4f" % ("deorph", DEORPHANN_MAP))

    print("")
    print("per-fold test mAP")
    print(wide.to_string())

    print("")
    print("=== paired across the folds ===")
    compare(wide, "edgesonly", "open")
    compare(wide, "pairfeat", "open")
    compare(wide, "pairfeat", "edgesonly")


if __name__ == "__main__":
    main()
