# Arpeggio contact masked attention vs open attention, all ten folds.
#
# Both arms are the same model on the same cached ESM-2 embeddings.
# The only difference is what the peptide residues are allowed to look
# at. The contact arm sees only the receptor residues Arpeggio says it
# touches in the predicted complex. The open arm sees everything.
# So any gap is the structural information, nothing else.
#
# This needs no MINT and no new embeddings, so it runs independently of
# the MINT job.
#
# Run it from the repo root:
#     python scripts/compare_contact.py --contacts ~/deorphann/arpeggio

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
from src.contact_attention import ContactAttentionModel, ContactMaskBuilder
from src.mint_pairs import project_root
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
SEEDS = [0, 1, 2]
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
NEGATIVES_PER_AGONIST = 10
GRAD_CLIP = 1.0

RANDOM_MAP = 0.0211

# t value for 95 percent confidence with 9 degrees of freedom.
T_CRITICAL = 2.26


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# One forward pass. Builds the pair specific mask for this batch.
def run_batch(model, encoder, builder, receptor_names, peptide_names):
    receptor_residues, receptor_lengths = encoder("receptor", receptor_names)
    peptide_residues, peptide_lengths = encoder("peptide", peptide_names)

    mask = None
    if model.use_contacts:
        mask = builder.build(
            receptor_names,
            peptide_names,
            peptide_residues.size(1),
            receptor_residues.size(1),
        )

    return model(
        receptor_residues,
        peptide_residues,
        receptor_lengths,
        peptide_lengths,
        contact_mask=mask,
    )


@torch.no_grad()
def score_pairs(model, encoder, builder, pairs, batch_size=256):
    model.eval()
    scores = []
    for receptor_names, peptide_names, _ in iterate_batches(pairs, batch_size, shuffle=False):
        logits = run_batch(model, encoder, builder, receptor_names, peptide_names)
        scores.append(logits.float().cpu())
    return torch.cat(scores).numpy()


def evaluate(model, encoder, builder, pairs):
    return metrics_from_scores(pairs, score_pairs(model, encoder, builder, pairs))


# Trains one fold once. Keeps the best epoch by validation mAP.
def train_fold(fold, encoder, builder, use_contacts, device, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = ContactAttentionModel(use_contacts=use_contacts).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_score = -1.0
    best_epoch = -1
    best_weights = None

    for epoch in range(EPOCHS):
        epoch_pairs = sample_epoch_pairs(train_pairs, NEGATIVES_PER_AGONIST, seed + epoch)

        model.train()
        for receptor_names, peptide_names, labels in iterate_batches(
                epoch_pairs, BATCH_SIZE, shuffle=True, generator=generator):
            optimizer.zero_grad()
            logits = run_batch(model, encoder, builder, receptor_names, peptide_names)
            loss = focal_loss(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        validation = evaluate(model, encoder, builder, val_pairs)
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
def run_fold(fold, encoder, builder, use_contacts, device, arm, fold_id):
    start = time.time()
    maps = []
    aurocs = []

    for seed in SEEDS:
        model = train_fold(fold, encoder, builder, use_contacts, device, seed)
        test = evaluate(model, encoder, builder, fold["test"])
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
    print("  %-8s fold %d  mAP %.4f (+-%.4f)  auroc %.4f  (%.0fs)"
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

    print("%-8s vs %-8s delta %+.4f  t %+.2f  p %.3f  | %d/%d wins | could detect %.4f"
          % (left, right, differences.mean(), t_value, p_value,
             wins, len(differences), detectable))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    args = parser.parse_args()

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

    print(str(len(folds)) + " folds, " + str(len(contacts)) + " pairs with contacts")

    encoder = CachedEncoder("650M", device=device)
    builder = ContactMaskBuilder(contacts, device=device)

    arms = [("contact", True), ("open", False)]

    rows = []
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        use_contacts = arms[arm_index][1]
        print("=== arm: " + arm + " ===", flush=True)

        for fold_id in range(len(folds)):
            rows.append(run_fold(
                folds[fold_id], encoder, builder, use_contacts, device, arm, fold_id))

    table = pd.DataFrame(rows)
    table.to_csv("contact_comparison.csv", index=False)
    wide = table.pivot(index="fold", columns="arm", values="test_map")

    print("")
    print("=== summary ===")
    for arm_index in range(len(arms)):
        arm = arms[arm_index][0]
        part = table[table["arm"] == arm]
        print("%-8s mAP %.4f +- %.4f | AUROC %.4f"
              % (arm, part["test_map"].mean(), part["test_map"].std(),
                 part["test_auroc"].mean()))
    print("%-8s mAP %.4f" % ("random", RANDOM_MAP))
    print("%-8s mAP %.4f" % ("deorph", 0.45))

    print("")
    print("per-fold test mAP")
    print(wide.to_string())

    print("")
    print("=== paired across the folds ===")
    compare(wide, "contact", "open")


if __name__ == "__main__":
    main()
