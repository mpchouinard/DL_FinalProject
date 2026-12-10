# Training and evaluation utilities for pooled agonist classifiers (ESM or MINT).

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from src.cached_encoder import CachedEncoder
from src.mint_encoder import MintPairEncoder


def iterate_batches(pairs, batch_size, shuffle, generator=None):
    receptors = pairs["GPCR name"].to_numpy()
    peptides = pairs["Peptide"].to_numpy()
    labels = pairs["binds"].to_numpy().astype(np.float32)

    if shuffle:
        order = torch.randperm(len(pairs), generator=generator).numpy()
    else:
        order = np.arange(len(pairs))

    for start in range(0, len(pairs), batch_size):
        batch = order[start : start + batch_size]
        yield list(receptors[batch]), list(peptides[batch]), torch.as_tensor(labels[batch])


def forward_batch(model, encoder, receptor_names, peptide_names, pocket_keeps=None):
    if isinstance(encoder, MintPairEncoder):
        rec, rec_lens, pep, pep_lens = encoder.batch(receptor_names, peptide_names)
        return model(rec, pep, rec_lens, pep_lens, keep=None)

    receptor_residues, receptor_lengths = encoder("receptor", receptor_names)
    peptide_residues, peptide_lengths = encoder("peptide", peptide_names)
    keep = None
    if pocket_keeps is not None and getattr(model, "use_pocket_mask", False):
        field = getattr(model, "mask_field", "ecl_or_pocket")
        keep = pocket_keeps[field](receptor_names, receptor_residues.size(1))
    return model(
        receptor_residues,
        peptide_residues,
        receptor_lengths,
        peptide_lengths,
        keep=keep,
    )


def focal_loss(logits, targets, gamma=2.0, alpha=0.75):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_true = torch.exp(-bce)
    class_weight = alpha * targets + (1 - alpha) * (1 - targets)
    return (class_weight * (1 - p_true) ** gamma * bce).mean()


def per_receptor_ap(pairs, scores):
    scored = pairs.assign(score=scores)
    ap = {}
    for receptor, group in scored.groupby("GPCR name"):
        if group["binds"].any():
            ap[receptor] = average_precision_score(group["binds"], group["score"])
    return ap


def topk_recall(pairs, scores, ks=(5, 17, 20)):
    scored = pairs.assign(score=scores)
    hits = {k: [] for k in ks}
    for _, group in scored.groupby("GPCR name"):
        if not group["binds"].any():
            continue
        ranked = group.sort_values("score", ascending=False)
        n_pos = float(group["binds"].sum())
        for k in ks:
            hits[k].append(ranked.head(k)["binds"].sum() / n_pos)
    return {f"top{k}": float(np.mean(hits[k])) for k in ks}


@torch.no_grad()
def predict_scores(model, encoder, pairs, batch_size=256, pocket_keeps=None):
    model.eval()
    scores = []
    for receptor_names, peptide_names, _ in iterate_batches(pairs, batch_size, shuffle=False):
        scores.append(
            forward_batch(model, encoder, receptor_names, peptide_names, pocket_keeps).float().cpu()
        )
    return torch.cat(scores).numpy()


def metrics_from_scores(pairs, scores):
    labels = pairs["binds"].to_numpy().astype(int)
    receptor_ap = per_receptor_ap(pairs, scores)
    agonist_fraction = pairs.groupby("GPCR name")["binds"].mean()
    return {
        "map": np.mean(list(receptor_ap.values())),
        "random_map": agonist_fraction[list(receptor_ap)].mean(),
        "receptor_ap": receptor_ap,
        "auprc": average_precision_score(labels, scores),
        "auroc": roc_auc_score(labels, scores),
        "n_agonists": int(labels.sum()),
        **topk_recall(pairs, scores),
    }


@torch.no_grad()
def evaluate(model, encoder, pairs, batch_size=256, pocket_keeps=None):
    return metrics_from_scores(
        pairs, predict_scores(model, encoder, pairs, batch_size=batch_size, pocket_keeps=pocket_keeps)
    )


def sample_epoch_pairs(train_pairs, negatives_per_agonist, seed):
    agonists = train_pairs[train_pairs["binds"]]
    negatives = train_pairs[~train_pairs["binds"]]
    n_negatives = min(len(negatives), negatives_per_agonist * len(agonists))
    return pd.concat([agonists, negatives.sample(n_negatives, random_state=seed)])


def train_pairs_for(fold, train_key="train"):
    if train_key in fold:
        return fold[train_key]
    if train_key == "train_full":
        return pd.concat([fold["train"], fold["hyperparameter_tuning"]])
    return fold["train"]


def holdout_validation(train_pairs, fraction=0.15, seed=0):
    rng = np.random.RandomState(seed)
    val_index = []
    for _, group in train_pairs.groupby("GPCR name"):
        positives = group.index[group["binds"]].to_numpy()
        negatives = group.index[~group["binds"]].to_numpy()
        n_neg = int(round(len(negatives) * fraction))
        if len(positives) > 0:
            n_pos = max(1, int(round(len(positives) * fraction)))
            val_index.extend(rng.choice(positives, n_pos, replace=False))
        if n_neg > 0:
            val_index.extend(rng.choice(negatives, n_neg, replace=False))
    validation = train_pairs.loc[val_index]
    return train_pairs.drop(index=val_index), validation


def validation_for(fold, train_pairs, seed):
    hpt = fold["hyperparameter_tuning"]
    key = ["GPCR name", "Peptide"]
    if len(train_pairs.merge(hpt[key], on=key, how="inner")) == 0:
        return train_pairs, hpt
    return holdout_validation(train_pairs, seed=seed)


def train_one_fold(
    fold,
    config,
    encoder,
    device,
    seed=0,
    fold_id=None,
    train_key="train",
    val_pairs=None,
    pocket_keeps=None,
):
    if fold_id is not None:
        print(f"--- fold {fold_id}  hpt families: {fold['hpt_families']}  train={train_key} ---")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_pairs = train_pairs_for(fold, train_key)
    if val_pairs is None:
        train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = config["model_factory"]().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )

    best_score, best_epoch, best_weights, best_val = -1.0, -1, None, None
    for epoch in range(config["epochs"]):
        epoch_pairs = sample_epoch_pairs(
            train_pairs, config["negatives_per_agonist"], seed + epoch
        )

        model.train()
        total_loss, n_batches = 0.0, 0
        for receptor_names, peptide_names, labels in iterate_batches(
            epoch_pairs, config["batch_size"], shuffle=True, generator=generator
        ):
            optimizer.zero_grad()
            logits = forward_batch(
                model, encoder, receptor_names, peptide_names, pocket_keeps=pocket_keeps
            )
            loss = config["loss_fn"](logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        val = evaluate(model, encoder, val_pairs, pocket_keeps=pocket_keeps)
        print(
            f"  epoch {epoch:2d}  train loss {total_loss / n_batches:.4f}  "
            f"val mAP {val['map']:.4f}  val AUPRC {val['auprc']:.4f}"
        )

        score = val[config["select_by"]]
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_val = val
            best_weights = {
                name: w.detach().cpu().clone() for name, w in model.state_dict().items()
            }
        elif epoch - best_epoch >= config["patience"]:
            print(f"  early stop (best epoch {best_epoch}, val mAP {best_score:.4f})")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    else:
        print("  warning: no finite validation score; keeping last epoch weights")
    if fold_id is not None and best_val is not None:
        print(f"  -> fold {fold_id} best val mAP {best_val['map']:.4f} (epoch {best_epoch})")
    return model, best_weights, best_val


DEFAULT_CONFIG = {
    "lr": 3e-4,
    "weight_decay": 0.1,
    "negatives_per_agonist": 10,
    "loss_fn": focal_loss,
    "batch_size": 32,
    "epochs": 30,
    "patience": 5,
    "select_by": "map",
    "grad_clip": 1.0,
}