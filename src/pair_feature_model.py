# DeorphaNN's AlphaFold pair representations as model inputs.
#
# Background. Six arms in a row came back null on the sequence side:
# embedding size, capacity, per fold tuning, the loss, interaction aware
# pretraining with MINT, and interface topology from the Arpeggio
# contact masks. Best of those was 0.1166 to 0.1360 mAP. Feeding
# DeorphaNN's own pair representation instead gave 0.3888 against their
# published 0.45, winning all ten folds at p 0.001.
#
# That jump is large enough that the controls matter more than squeezing
# out more performance, so most of the arms below exist to attack the
# result rather than improve it.
#
# The arms:
#
#   open        ESM-2 with open cross attention. The old baseline at
#               0.1166, carried along so every run re-checks that the
#               harness has not moved.
#
#   pairfeat    ESM-2 with contact masked attention plus the pooled edge
#               vectors. Came in below edgesonly, which is why the
#               sequence branch is suspected of diluting rather than
#               adding.
#
#   edgesonly   mean and max over the pooled edge vectors, no sequence.
#               The 0.3888 result.
#
#   edgecount   log of the edge count and nothing else, one scalar. The
#               confound control. masked_max partially leaks interface
#               size, since a max over 95 edges tends to exceed a max
#               over 10, so this asks whether size alone explains the
#               result. If this arm lands near edgesonly then the claim
#               is only that AlphaFold predicts larger interfaces for
#               real binders, which is a far weaker statement.
#
#   shuffled    each pair gets another pair's edge vectors, resampled to
#               its own edge count. Count is preserved and chemistry is
#               scrambled, so this should collapse toward random. If it
#               does not, something leaks and the number is not real.
#
#   edgeattn    attention pooling over the edges in place of the mean,
#               keeping the readout width identical to edgesonly so the
#               only thing changing is how the edges are combined.
#
#   nodesonly   DeorphaNN's per residue node features, pooled at the
#               interface and over the whole chain. The other half of
#               their model's input.
#
#   nodefeat    node features and edge features together, which is
#               their full input minus the GNN and the ensemble.
#
# Worth stating plainly in the writeup: these are DeorphaNN's own
# AlphaFold outputs. An arm that wins here is not evidence our pipeline
# is better. It is evidence about which input carries the signal.

import numpy as np
import torch
from torch import nn

from src.contact_attention import masked_mean
from src.mint_pairs import pair_key

FEATURE_DIM = 128

# Node features are stored as four stacked 128 vectors per pair:
# receptor at the interface, receptor over the whole chain, peptide at
# the interface, peptide over the whole chain.
NODE_BLOCKS = 4

MODES = (
    "open",
    "pairfeat",
    "edgesonly",
    "edgecount",
    "shuffled",
    "edgeattn",
    "nodesonly",
    "nodefeat",
    "confonly",
    "confall",
)

# AlphaFold confidence, six pLDDT scalars per pair. See
# src.confidence_features for what each one is.
CONFIDENCE_DIM = 6


# Pads a batch of per pair edge features into one tensor. Returns the
# features and a padding mask that is True where there is no edge.
#
# With shuffle_seed set, every pair is handed another pair's vectors,
# resampled with replacement to its own edge count. The donor map is
# fixed once at construction, so the shuffled arm trains on a stable
# scrambled dataset rather than on fresh noise every epoch.
class EdgeFeatureBuilder:
    def __init__(self, table, device="cpu", feature_dim=FEATURE_DIM,
                 shuffle_seed=None):
        self.table = table
        self.device = device
        self.feature_dim = feature_dim
        self.donors = None
        self.generator = None

        if shuffle_seed is not None:
            rng = np.random.default_rng(shuffle_seed)
            keys = sorted(table.keys())
            order = rng.permutation(len(keys))

            # A derangement would be tidier, but a plain permutation
            # leaves only about one pair in e holding its own vectors,
            # which cannot carry a result on its own.
            self.donors = {}
            for position in range(len(keys)):
                self.donors[keys[position]] = keys[order[position]]
            self.generator = np.random.default_rng(shuffle_seed + 1)

    def missing(self, receptor_names, peptide_names):
        count = 0
        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.table:
                count = count + 1
        return count

    def features_for(self, key):
        if key not in self.table:
            return np.zeros((0, self.feature_dim), dtype=np.float32)

        own = self.table[key][0]
        if self.donors is None:
            return own

        donor_key = self.donors.get(key, key)
        donor = self.table[donor_key][0]

        if len(own) == 0 or len(donor) == 0:
            return np.zeros((len(own), self.feature_dim), dtype=np.float32)

        picks = self.generator.integers(0, len(donor), len(own))
        return donor[picks]

    def build(self, receptor_names, peptide_names):
        blocks = []
        counts = []

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            features = self.features_for(key)
            blocks.append(features)
            counts.append(len(features))

        width = max(counts)

        # A batch where every pair has zero contacts would give a width
        # of zero, which torch will not slice. Keep one padded slot.
        if width == 0:
            width = 1

        padded = torch.zeros(
            (len(blocks), width, self.feature_dim),
            dtype=torch.float32,
            device=self.device,
        )
        padding = torch.ones(
            (len(blocks), width),
            dtype=torch.bool,
            device=self.device,
        )

        for position in range(len(blocks)):
            size = counts[position]
            if size == 0:
                continue
            values = torch.as_tensor(blocks[position], dtype=torch.float32,
                                     device=self.device)
            padded[position, :size, :] = values
            padding[position, :size] = False

        return padded, padding


# Pads a batch of per pair node features. Every pair has exactly
# NODE_BLOCKS vectors, so there is nothing to mask. A pair absent from
# the cache gets zeros.
class NodeFeatureBuilder:
    def __init__(self, table, device="cpu", feature_dim=FEATURE_DIM):
        self.table = table
        self.device = device
        self.feature_dim = feature_dim

    def missing(self, receptor_names, peptide_names):
        count = 0
        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.table:
                count = count + 1
        return count

    def build(self, receptor_names, peptide_names):
        width = NODE_BLOCKS * self.feature_dim
        values = torch.zeros(
            (len(receptor_names), width),
            dtype=torch.float32,
            device=self.device,
        )

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.table:
                continue
            block = np.asarray(self.table[key], dtype=np.float32).reshape(-1)
            values[position, :len(block)] = torch.as_tensor(
                block, dtype=torch.float32, device=self.device)

        return values


# Pads a batch of per pair confidence scalars. Like the node builder
# there is nothing to mask, because every pair has the same six
# numbers. A pair absent from the cache gets zeros.
class ConfidenceBuilder:
    def __init__(self, table, device="cpu"):
        self.table = table
        self.device = device

    def missing(self, receptor_names, peptide_names):
        count = 0
        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.table:
                count = count + 1
        return count

    def build(self, receptor_names, peptide_names):
        values = torch.zeros(
            (len(receptor_names), CONFIDENCE_DIM),
            dtype=torch.float32,
            device=self.device,
        )

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.table:
                continue
            block = np.asarray(self.table[key], dtype=np.float32).reshape(-1)
            values[position, :len(block)] = torch.as_tensor(
                block, dtype=torch.float32, device=self.device)

        return values


# Max over the real edges only. Pairs with no edges come back as zeros
# rather than as negative infinity, which would wreck the next layer.
def masked_max(values, padding_mask):
    filled = values.masked_fill(padding_mask.unsqueeze(-1), float("-inf"))
    pooled = filled.max(dim=1).values
    empty = padding_mask.all(dim=1, keepdim=True)
    return torch.where(empty, torch.zeros_like(pooled), pooled)


class PairFeatureModel(nn.Module):
    def __init__(self, mode="pairfeat", input_dim=1280, embedding_dim=128,
                 num_heads=4, hidden_dim=64, dropout=0.1,
                 feature_dim=FEATURE_DIM):
        super().__init__()

        if mode not in MODES:
            raise ValueError("unknown mode: " + str(mode))

        self.mode = mode
        self.num_heads = num_heads

        self.use_sequence = mode in ("pairfeat", "open")
        self.use_contacts = mode == "pairfeat"
        self.use_edges = mode in ("pairfeat", "edgesonly", "shuffled",
                                  "edgeattn", "nodefeat", "confall")
        self.use_edge_attention = mode == "edgeattn"
        self.use_count = mode == "edgecount"
        self.use_nodes = mode in ("nodesonly", "nodefeat", "confall")
        self.use_confidence = mode in ("confonly", "confall")

        # The shuffled arm needs the scrambled builder, and the count
        # arm needs the padding mask to work out edge counts, so both
        # still ask the comparison script for an edge batch.
        self.needs_edge_batch = self.use_edges or self.use_count

        readout_width = 0

        if self.use_sequence:
            self.receptor_proj = nn.Linear(input_dim, embedding_dim)
            self.peptide_proj = nn.Linear(input_dim, embedding_dim)
            self.receptor_norm = nn.LayerNorm(embedding_dim)
            self.peptide_norm = nn.LayerNorm(embedding_dim)

            self.cross_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attended_norm = nn.LayerNorm(embedding_dim)
            self.attended_dropout = nn.Dropout(dropout)
            readout_width = readout_width + 3 * embedding_dim

        if self.use_edges:
            # AlphaFold pair values come at an unknown scale, so they
            # get normalised before anything learns from them. Without
            # this the edge branch can swamp the sequence branch purely
            # on magnitude.
            self.edge_norm = nn.LayerNorm(feature_dim)
            self.edge_proj = nn.Linear(feature_dim, embedding_dim)
            self.edge_act = nn.GELU()
            self.edge_dropout = nn.Dropout(dropout)
            readout_width = readout_width + 2 * embedding_dim

            if self.use_edge_attention:
                self.edge_score = nn.Linear(embedding_dim, 1)

        if self.use_count:
            # No LayerNorm here. Normalising a single feature across its
            # own one element dimension maps every value to zero, which
            # would silently turn this into a bias only model and make
            # the control meaningless.
            readout_width = readout_width + 1

        if self.use_nodes:
            self.node_norm = nn.LayerNorm(NODE_BLOCKS * feature_dim)
            self.node_proj = nn.Linear(NODE_BLOCKS * feature_dim, embedding_dim)
            self.node_act = nn.GELU()
            self.node_dropout = nn.Dropout(dropout)
            readout_width = readout_width + embedding_dim

        if self.use_confidence:
            # No LayerNorm and no projection, for the same reason the
            # count arm has none. LayerNorm across six features would
            # centre each pair on its own mean and throw away the
            # absolute pLDDT level, which is the whole signal being
            # tested. The scalars arrive already divided by 100, so
            # they are on a sane scale, and the readout can weight
            # them however it likes.
            readout_width = readout_width + CONFIDENCE_DIM

        self.classifier = nn.Sequential(
            nn.Linear(readout_width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def sequence_features(self, receptor_residues, peptide_residues,
                          receptor_lengths, peptide_lengths, contact_mask):
        dtype = self.cross_attention.in_proj_weight.dtype
        receptor_residues = receptor_residues.to(dtype=dtype)
        peptide_residues = peptide_residues.to(dtype=dtype)

        device = receptor_residues.device
        receptor_lengths = torch.as_tensor(receptor_lengths, device=device)
        peptide_lengths = torch.as_tensor(peptide_lengths, device=device)

        receptor_width = receptor_residues.size(1)
        peptide_width = peptide_residues.size(1)

        receptor_padding = (
            torch.arange(receptor_width, device=device)[None, :]
            >= receptor_lengths[:, None]
        )
        peptide_padding = (
            torch.arange(peptide_width, device=device)[None, :]
            >= peptide_lengths[:, None]
        )

        receptor = self.receptor_norm(self.receptor_proj(receptor_residues))
        peptide = self.peptide_norm(self.peptide_proj(peptide_residues))

        attention_mask = None
        if self.use_contacts and contact_mask is not None:
            valid = ~receptor_padding
            allowed = contact_mask & valid.unsqueeze(1)

            # An all blocked softmax row returns NaN and poisons the
            # batch. Peptide residues that touch nothing see everything.
            fallback = valid.unsqueeze(1).expand_as(allowed)
            empty = ~allowed.any(dim=-1, keepdim=True)
            allowed = torch.where(empty, fallback, allowed)

            blocked = ~allowed
            blocked = blocked.repeat_interleave(self.num_heads, dim=0)
            attention_mask = blocked

        attended, _ = self.cross_attention(
            query=peptide,
            key=receptor,
            value=receptor,
            key_padding_mask=receptor_padding,
            attn_mask=attention_mask,
            need_weights=False,
        )
        attended = self.attended_norm(peptide + self.attended_dropout(attended))

        peptide_pool = masked_mean(peptide, peptide_padding)
        receptor_pool = masked_mean(receptor, receptor_padding)
        attended_pool = masked_mean(attended, peptide_padding)

        return [peptide_pool, receptor_pool, attended_pool]

    def attention_pool(self, hidden, edge_padding):
        scores = self.edge_score(hidden).squeeze(-1)
        scores = scores.masked_fill(edge_padding, float("-inf"))

        # An all padded row is all negative infinity, and softmax of
        # that is NaN. Flatten those rows to zero before the softmax and
        # zero the result afterwards.
        empty = edge_padding.all(dim=1, keepdim=True)
        scores = torch.where(empty.expand_as(scores),
                             torch.zeros_like(scores), scores)

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1)
        return torch.where(empty, torch.zeros_like(pooled), pooled)

    def edge_features(self, edge_values, edge_padding):
        dtype = self.edge_proj.weight.dtype
        edge_values = edge_values.to(dtype=dtype)

        hidden = self.edge_norm(edge_values)
        hidden = self.edge_act(self.edge_proj(hidden))
        hidden = self.edge_dropout(hidden)

        if self.use_edge_attention:
            first = self.attention_pool(hidden, edge_padding)
        else:
            first = masked_mean(hidden, edge_padding)

        return [first, masked_max(hidden, edge_padding)]

    def count_features(self, edge_padding):
        counts = (~edge_padding).sum(dim=1, keepdim=True)
        return [torch.log1p(counts.to(dtype=torch.float32))]

    def node_features(self, node_values):
        dtype = self.node_proj.weight.dtype
        hidden = self.node_norm(node_values.to(dtype=dtype))
        hidden = self.node_act(self.node_proj(hidden))
        return [self.node_dropout(hidden)]

    def forward(self, receptor_residues=None, peptide_residues=None,
                receptor_lengths=None, peptide_lengths=None,
                contact_mask=None, edge_values=None, edge_padding=None,
                node_values=None, confidence_values=None):
        parts = []

        if self.use_sequence:
            parts.extend(self.sequence_features(
                receptor_residues, peptide_residues,
                receptor_lengths, peptide_lengths, contact_mask))

        if self.use_edges:
            parts.extend(self.edge_features(edge_values, edge_padding))

        if self.use_count:
            parts.extend(self.count_features(edge_padding))

        if self.use_nodes:
            parts.extend(self.node_features(node_values))

        if self.use_confidence:
            parts.append(confidence_values)

        features = torch.cat(parts, dim=-1)
        return self.classifier(features).squeeze(-1)
