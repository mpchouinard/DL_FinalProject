# DeorphaNN pair representation features against the sequence baseline.
#
#     python scripts/compare_pairfeat.py --contacts ~/deorphann/arpeggio
#
# Every arm runs on the same ten folds, the same seeds, and the same
# loss as every earlier comparison in this project. So the numbers sit
# next to the older ones with no adjustment.
#
# Arms are chosen with --arms. See src.pair_feature_model for what each
# one does. The default set needs only the edge cache. The two node arms
# also need --nodes, built by src.node_features.
#
# Read the open arm first. It scored 0.1166 to 0.1360 on earlier runs.
# If it comes back far from that then the harness moved and nothing
# else in the table means anything yet.
#
# After that, read edgecount and shuffled. Those two decide whether the
# edgesonly result is real:
#
#   edgecount near edgesonly  means interface size explains it, and the
#                             claim shrinks to AlphaFold predicting
#                             larger interfaces for real binders
#   shuffled near edgesonly   means something leaks and the number is
#                             not trustworthy
#
# Both should land far below edgesonly. If they do, the result holds.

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
from src.node_features import load_node_features
from src.confidence_features import load_confidence_features
from src.contact_gnn import ContactGNN, GraphBatchBuilder
from src.graph_nodes import load_graph_nodes
from src.mint_residues import load_any_mint_cache
from src.pair_feature_model import (ConfidenceBuilder, EdgeFeatureBuilder,
                                    MODES, NodeFeatureBuilder,
                                    PairFeatureModel)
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
DEFAULT_SEEDS = 3

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45

# t value for 95 percent confidence with 9 degrees of freedom. The
# paired test runs across the ten folds whatever the seed count, so
# this does not change with --seeds. Extra seeds tighten each fold
# mean instead. That shrinks the spread of the differences and so
# lowers the smallest effect the test can resolve.
T_CRITICAL = 2.26

# The scrambled edge map is fixed by this seed, so the shuffled arm
# trains on one stable scrambled dataset rather than fresh noise.
SHUFFLE_SEED = 1234

# Arms that need no node cache. The node arms are opt in because the
# node cache takes a separate extraction run.
DEFAULT_ARMS = ("edgesonly", "edgecount", "shuffled", "edgeattn",
                "pairfeat", "open")

NODE_ARMS = ("nodesonly", "nodefeat", "confall")

# Arms that run a graph network over the contact graph instead of
# pooling it. These need the per residue node cache, not the pooled
# one, and they build a different kind of batch.
GRAPH_ARMS = ("gnn", "gnnmint", "gnnall", "gnnfull")

# Graph arms that also want the pLDDT scalars at the readout.
GRAPH_CONFIDENCE_ARMS = ("gnnfull",)

# Arms that need the AlphaFold confidence cache.
CONFIDENCE_ARMS = ("confonly", "confall")

# Which pairs of arms to test against each other, most important first.
COMPARISONS = (
    ("edgesonly", "open"),
    ("edgecount", "edgesonly"),
    ("shuffled", "edgesonly"),
    ("shuffled", "open"),
    ("edgecount", "open"),
    ("edgeattn", "edgesonly"),
    ("pairfeat", "edgesonly"),
    ("nodesonly", "edgesonly"),
    ("nodefeat", "edgesonly"),
    ("nodefeat", "open"),
    ("confonly", "edgesonly"),
    ("confonly", "open"),
    ("confall", "nodefeat"),
    ("gnn", "nodefeat"),
    ("gnn", "edgesonly"),
    ("gnnmint", "gnn"),
    ("gnnmint", "nodefeat"),
)

# A whole receptor is 339 pairs. At or under this is scattered gaps in
# DeorphaNN's archive. Above it means a partial extraction run.
MAX_MISSING_PAIRS = 50
MAX_MISSING_SHOWN = 10


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Holds every builder a batch might need. Each arm asks for only the
# inputs its own mode uses, so an arm with no sequence branch never
# pays for an ESM lookup.
class BatchInputs:
    def __init__(self, encoder, mask_builder, edge_builder,
                 shuffled_builder, node_builder, confidence_builder,
                 graph_builder=None):
        self.encoder = encoder
        self.mask_builder = mask_builder
        self.edge_builder = edge_builder
        self.shuffled_builder = shuffled_builder
        self.node_builder = node_builder
        self.confidence_builder = confidence_builder
        self.graph_builder = graph_builder

    def edges_for(self, mode):
        if mode == "shuffled":
            return self.shuffled_builder
        return self.edge_builder

    def build(self, model, receptor_names, peptide_names):
        inputs = {}
        inputs["receptor_residues"] = None
        inputs["peptide_residues"] = None
        inputs["receptor_lengths"] = None
        inputs["peptide_lengths"] = None
        inputs["contact_mask"] = None
        inputs["edge_values"] = None
        inputs["edge_padding"] = None
        inputs["node_values"] = None
        inputs["confidence_values"] = None
        inputs["graph_batch"] = None

        if getattr(model, "use_graph", False):
            inputs["graph_batch"] = self.graph_builder.build(
                receptor_names, peptide_names)
            return inputs

        if model.use_sequence:
            residues, lengths = self.encoder("receptor", receptor_names)
            inputs["receptor_residues"] = residues
            inputs["receptor_lengths"] = lengths

            residues, lengths = self.encoder("peptide", peptide_names)
            inputs["peptide_residues"] = residues
            inputs["peptide_lengths"] = lengths

            if model.use_contacts:
                inputs["contact_mask"] = self.mask_builder.build(
                    receptor_names,
                    peptide_names,
                    inputs["peptide_residues"].size(1),
                    inputs["receptor_residues"].size(1),
                )

        if model.needs_edge_batch:
            builder = self.edges_for(model.mode)
            values, padding = builder.build(receptor_names, peptide_names)
            inputs["edge_values"] = values
            inputs["edge_padding"] = padding

        if model.use_nodes:
            inputs["node_values"] = self.node_builder.build(
                receptor_names, peptide_names)

        if model.use_confidence:
            inputs["confidence_values"] = self.confidence_builder.build(
                receptor_names, peptide_names)

        return inputs


# Refuses to train on a half built cache, but tolerates the handful of
# pairs DeorphaNN never published. A whole receptor missing means the
# extraction stopped early, which would train on zero vectors and
# manufacture a false null. A few scattered pairs are archive gaps. The
# Arpeggio contacts list the pair but interaction.h5 has no dataset for
# it. Those get a zero descriptor, which is what an absent interface
# should look like anyway.
def check_coverage(folds, table, label):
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

    print(label + " pairs needed : " + str(len(needed)))
    print(label + " in the cache : " + str(len(needed) - len(absent)))

    if len(absent) == 0:
        return

    share = 100.0 * len(absent) / len(needed)
    print("")
    print("missing from cache : " + str(len(absent))
          + "  (%.3f percent)" % share)
    print("  of those agonists: " + str(absent_agonists))

    shown = sorted(absent)
    shown = shown[:MAX_MISSING_SHOWN]

    for key in shown:
        receptor_name, peptide_name = key.split(chr(0))
        if needed[key]:
            tag = "agonist"
        else:
            tag = "negative"
        print("  " + receptor_name + "  " + peptide_name + "  " + tag)

    if len(absent) > MAX_MISSING_SHOWN:
        print("  ... and " + str(len(absent) - MAX_MISSING_SHOWN) + " more")

    if len(absent) > MAX_MISSING_PAIRS:
        print("")
        print("Too many to be archive gaps. The extraction stopped early.")
        print("Check squeue, then resubmit the extraction script to carry")
        print("on from the last finished receptor.")
        sys.exit(1)

    print("")
    print("Few enough to be gaps in DeorphaNN's archive rather than a")
    print("partial extraction. Those pairs train on a zero descriptor.")
    print("Carrying on. Say so in the writeup.")


def run_batch(model, inputs, receptor_names, peptide_names):
    built = inputs.build(model, receptor_names, peptide_names)
    return model(
        receptor_residues=built["receptor_residues"],
        peptide_residues=built["peptide_residues"],
        receptor_lengths=built["receptor_lengths"],
        peptide_lengths=built["peptide_lengths"],
        contact_mask=built["contact_mask"],
        edge_values=built["edge_values"],
        edge_padding=built["edge_padding"],
        node_values=built["node_values"],
        confidence_values=built["confidence_values"],
        graph_batch=built["graph_batch"],
    )


@torch.no_grad()
def score_pairs(model, inputs, pairs, batch_size=256):
    model.eval()
    scores = []
    for receptor_names, peptide_names, _ in iterate_batches(
            pairs, batch_size, shuffle=False):
        logits = run_batch(model, inputs, receptor_names, peptide_names)
        scores.append(logits.float().cpu())
    return torch.cat(scores).numpy()


def evaluate(model, inputs, pairs):
    scores = score_pairs(model, inputs, pairs)
    return metrics_from_scores(pairs, scores)


# Picks the right network for an arm. The graph arms are a different
# class, not another mode of the pooled model, because they consume a
# batch of graphs rather than padded tensors.
def build_model(mode, inputs):
    if mode in GRAPH_ARMS:
        extra = 0
        extra_edge = 0
        if inputs.graph_builder is not None:
            extra = inputs.graph_builder.mint_dim
            extra_edge = inputs.graph_builder.mint_edge_dim
        return ContactGNN(mode=mode, extra_node_dim=extra,
                          extra_edge_dim=extra_edge)
    return PairFeatureModel(mode=mode)


# Trains one fold once. Keeps the best epoch by validation mAP.
def train_fold(fold, inputs, mode, device, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    train_pairs = train_pairs_for(fold, "train")
    train_pairs, val_pairs = validation_for(fold, train_pairs, seed)

    model = build_model(mode, inputs).to(device)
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
            logits = run_batch(model, inputs, receptor_names, peptide_names)
            loss = focal_loss(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        validation = evaluate(model, inputs, val_pairs)
        score = validation["map"]

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {}
            for name in model.state_dict():
                weight = model.state_dict()[name]
                best_weights[name] = weight.detach().cpu().clone()
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


# Trains one fold once per seed and reports the result two ways.
#
# test_map is the mean mAP of the single models, which is what every
# earlier run reported and is kept so the numbers stay comparable.
#
# ens_map scores the seeds as one ensemble. The predictions are
# averaged first and the metric is computed once, which is a
# different thing from averaging the metrics. DeorphaNN uses a ten
# model bootstrap ensemble, so this is the like for like comparison.
# Averaging already costs nothing, because the models are trained
# either way.
#
# Probabilities are averaged, not logits. Two seeds can put their
# logits on quite different scales, and one model with large logits
# would otherwise decide the ordering on its own.
def run_fold(fold, inputs, mode, device, fold_id, seeds):
    start = time.time()
    maps = []
    aurocs = []
    stacked = []

    for seed in seeds:
        model = train_fold(fold, inputs, mode, device, seed)
        scores = score_pairs(model, inputs, fold["test"])
        test = metrics_from_scores(fold["test"], scores)
        maps.append(test["map"])
        aurocs.append(test["auroc"])
        stacked.append(1.0 / (1.0 + np.exp(-scores)))

    pooled = np.mean(np.stack(stacked, axis=0), axis=0)
    ensemble = metrics_from_scores(fold["test"], pooled)

    row = {}
    row["arm"] = mode
    row["fold"] = fold_id
    row["test_map"] = float(np.mean(maps))
    row["test_map_sd"] = float(np.std(maps, ddof=1))
    row["test_auroc"] = float(np.mean(aurocs))
    row["ens_map"] = float(ensemble["map"])
    row["ens_auroc"] = float(ensemble["auroc"])
    row["seconds"] = round(time.time() - start, 1)

    print("  %-10s fold %d  mAP %.4f (+-%.4f)  ens %.4f  auroc %.4f  (%.0fs)"
          % (mode, fold_id, row["test_map"], row["test_map_sd"],
             row["ens_map"], row["test_auroc"], row["seconds"]), flush=True)
    return row


# Paired comparison of two arms across the folds.
def compare(wide, left, right):
    if left not in wide.columns:
        return
    if right not in wide.columns:
        return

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


def parse_arms(text):
    arms = []
    for piece in text.split(","):
        name = piece.strip()
        if len(name) == 0:
            continue
        if name not in MODES and name not in GRAPH_ARMS:
            raise ValueError("unknown arm: " + name)
        if name not in arms:
            arms.append(name)

    if len(arms) == 0:
        raise ValueError("no arms given")
    return arms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    parser.add_argument("--features", default="embeddings/pair_features.h5",
                        help="edge cache built by src.pair_features")
    parser.add_argument("--nodes", default=None,
                        help="node cache built by src.node_features")
    parser.add_argument("--confidence", default=None,
                        help="pLDDT cache built by src.confidence_features")
    parser.add_argument("--graph-nodes", default=None,
                        help="per residue node cache built by src.graph_nodes")
    parser.add_argument("--mint", default=None,
                        help="per residue MINT cache, for the gnnmint arm")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                        help="comma separated arm names")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help="seeds per fold, more tightens the paired test")
    parser.add_argument("--out", default="pairfeat_comparison.csv",
                        help="where to write the per fold table")
    args = parser.parse_args()

    arms = parse_arms(args.arms)
    seeds = list(range(args.seeds))

    wants_nodes = False
    for arm in arms:
        if arm in NODE_ARMS:
            wants_nodes = True

    wants_confidence = False
    for arm in arms:
        if arm in CONFIDENCE_ARMS:
            wants_confidence = True
        if arm in GRAPH_CONFIDENCE_ARMS:
            wants_confidence = True

    wants_graph = False
    wants_mint = False
    for arm in arms:
        if arm in GRAPH_ARMS:
            wants_graph = True
        if arm == "gnnmint":
            wants_mint = True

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
        print("no edge cache at " + features_path)
        print("Build it first with sbatch scripts/pair_features.sh")
        sys.exit(1)

    print("loading the edge cache")
    edge_table = load_pair_features(features_path)

    edge_count = 0
    for key in edge_table:
        edge_count = edge_count + len(edge_table[key][0])

    print("cached pairs       : " + str(len(edge_table)))
    print("cached edges       : " + str(edge_count))
    print("arpeggio edges     : " + str(total_edges))

    if edge_count != total_edges:
        shortfall = total_edges - edge_count
        share = 100.0 * abs(shortfall) / total_edges
        print("shortfall          : " + str(shortfall)
              + "  (%.3f percent)" % share)
        print("")
        print("The cache holds fewer edges than Arpeggio lists. A small")
        print("gap matches the pairs named below. A large one means the")
        print("extraction stopped early.")

    check_coverage(folds, edge_table, "edge")

    node_table = {}
    if wants_nodes:
        if args.nodes is None:
            print("")
            print("Arms " + str(NODE_ARMS) + " need --nodes.")
            print("Build that cache with sbatch scripts/node_features.sh")
            sys.exit(1)

        nodes_path = os.path.expanduser(args.nodes)
        if not os.path.exists(nodes_path):
            print("no node cache at " + nodes_path)
            sys.exit(1)

        print("")
        print("loading the node cache")
        node_table = load_node_features(nodes_path)
        print("cached pairs       : " + str(len(node_table)))
        check_coverage(folds, node_table, "node")

    confidence_table = {}
    if wants_confidence:
        if args.confidence is None:
            print("")
            print("Arms " + str(CONFIDENCE_ARMS + GRAPH_CONFIDENCE_ARMS)
              + " need --confidence.")
            print("Build that cache with sbatch scripts/confidence_features.sh")
            sys.exit(1)

        confidence_path = os.path.expanduser(args.confidence)
        if not os.path.exists(confidence_path):
            print("no confidence cache at " + confidence_path)
            sys.exit(1)

        print("")
        print("loading the confidence cache")
        confidence_table = load_confidence_features(confidence_path)
        print("cached pairs       : " + str(len(confidence_table)))
        check_coverage(folds, confidence_table, "confidence")

    graph_builder = None
    if wants_graph:
        if args.graph_nodes is None:
            print("")
            print("Arms " + str(GRAPH_ARMS) + " need --graph-nodes.")
            print("Build that cache with sbatch scripts/graph_nodes.sh")
            sys.exit(1)

        graph_path = os.path.expanduser(args.graph_nodes)
        if not os.path.exists(graph_path):
            print("no graph node cache at " + graph_path)
            sys.exit(1)

        print("")
        print("loading the per residue node cache")
        graph_table = load_graph_nodes(graph_path)
        print("cached pairs       : " + str(len(graph_table)))
        check_coverage(folds, graph_table, "graph node")

        mint_table = None
        if wants_mint:
            if args.mint is None:
                print("")
                print("The gnnmint arm needs --mint.")
                print("Build that cache with sbatch scripts/mint_residues.sh")
                sys.exit(1)

            mint_path = os.path.expanduser(args.mint)
            if not os.path.exists(mint_path):
                print("no MINT cache at " + mint_path)
                sys.exit(1)

            print("")
            print("loading the MINT residue cache")
            mint_table = load_any_mint_cache(mint_path)
            print("cached pairs       : " + str(len(mint_table)))
            check_coverage(folds, mint_table, "MINT")

        graph_builder = GraphBatchBuilder(graph_table, edge_table,
                                          device=device,
                                          mint_table=mint_table)

    print("")
    print(str(len(folds)) + " folds, " + str(len(contacts)) + " pairs with contacts")
    print("arms               : " + ", ".join(arms))
    print("seeds per fold     : " + str(len(seeds)))
    print("writing            : " + args.out)

    encoder = CachedEncoder("650M", device=device)
    inputs = BatchInputs(
        encoder,
        ContactMaskBuilder(contacts, device=device),
        EdgeFeatureBuilder(edge_table, device=device),
        EdgeFeatureBuilder(edge_table, device=device,
                           shuffle_seed=SHUFFLE_SEED),
        NodeFeatureBuilder(node_table, device=device),
        ConfidenceBuilder(confidence_table, device=device),
        graph_builder,
    )

    rows = []
    for mode in arms:
        print("")
        print("=== arm: " + mode + " ===", flush=True)
        for fold_id in range(len(folds)):
            rows.append(run_fold(folds[fold_id], inputs, mode,
                                 device, fold_id, seeds))

    table_out = pd.DataFrame(rows)
    table_out.to_csv(args.out, index=False)
    wide = table_out.pivot(index="fold", columns="arm", values="test_map")
    wide_ens = table_out.pivot(index="fold", columns="arm", values="ens_map")

    print("")
    print("=== summary ===")
    print("%-10s %8s %8s %8s %8s"
          % ("arm", "mAP", "sd", "ens mAP", "AUROC"))
    for mode in arms:
        part = table_out[table_out["arm"] == mode]
        print("%-10s %8.4f %8.4f %8.4f %8.4f"
              % (mode, part["test_map"].mean(), part["test_map"].std(),
                 part["ens_map"].mean(), part["test_auroc"].mean()))
    print("%-10s %8.4f" % ("random", RANDOM_MAP))
    print("%-10s %8.4f" % ("deorph", DEORPHANN_MAP))

    print("")
    print("ensembling the seeds instead of averaging their scores")
    for mode in arms:
        part = table_out[table_out["arm"] == mode]
        gain = part["ens_map"].mean() - part["test_map"].mean()
        print("  %-10s %+.4f" % (mode, gain))

    print("")
    print("per-fold test mAP")
    print(wide.to_string())

    print("")
    print("=== paired across the folds, single models ===")
    for pairing in COMPARISONS:
        compare(wide, pairing[0], pairing[1])

    print("")
    print("=== paired across the folds, ensembled ===")
    for pairing in COMPARISONS:
        compare(wide_ens, pairing[0], pairing[1])


if __name__ == "__main__":
    main()
