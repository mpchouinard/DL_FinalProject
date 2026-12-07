# DeorphaNN's AlphaFold pair representations as per edge features.
#
# Background. Six arms in a row came back null, the last of them the
# Arpeggio contact masked attention. Those masks say which residues
# touch but nothing about how. DeorphaNN's own input carries a learned
# 128 vector for every receptor by peptide residue position, which is
# the one thing we never had. src.pair_features caches those vectors at
# the contact positions. This turns them into a model input.
#
# Three arms, and the middle one is the point of the exercise:
#
#   edgesonly   the pooled edge vectors and nothing else. No ESM-2, no
#               attention, no sequence. If DeorphaNN's margin lives in
#               the pair representation then this arm should clear 0.136
#               on its own. If it lands near 0.136 as well, then even
#               their own input does not carry the signal through our
#               split, and that is a result about the evaluation rather
#               than about features.
#
#   pairfeat    contact masked cross attention over ESM-2 with the
#               pooled edge vectors added to the readout. The best case
#               if both sources contribute something.
#
#   open        the existing open attention control. It scored 0.1360
#               last run, so it doubles as a check that nothing in the
#               harness moved underneath us.
#
# Edge counts run from 0 to 95 per pair with a median of 29, so padding
# to the batch maximum is cheap. Pairs with no contacts keep a zero
# descriptor rather than being dropped, because DeorphaNN only models
# peptides inside the pocket and that absence is itself informative.
#
# One thing worth stating in the writeup. These are DeorphaNN's own
# AlphaFold outputs, so an arm that wins here is not evidence that our
# pipeline is better. It would be evidence about which input carries
# the signal, which is a different and in some ways more useful claim.

import numpy as np
import torch
from torch import nn

from src.contact_attention import masked_mean
from src.mint_pairs import pair_key

FEATURE_DIM = 128


# Pads a batch of per pair edge features into one tensor.
# Returns the features, a padding mask that is True where there is no
# edge, and how many real edges each pair had.
class EdgeFeatureBuilder:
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
        blocks = []
        counts = []

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key in self.table:
                features = self.table[key][0]
            else:
                features = np.zeros((0, self.feature_dim), dtype=np.float32)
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

        if mode not in ("pairfeat", "edgesonly", "open"):
            raise ValueError("unknown mode: " + str(mode))

        self.mode = mode
        self.num_heads = num_heads

        self.use_edges = mode in ("pairfeat", "edgesonly")
        self.use_sequence = mode in ("pairfeat", "open")
        self.use_contacts = mode == "pairfeat"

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

    def edge_features(self, edge_values, edge_padding):
        dtype = self.edge_proj.weight.dtype
        edge_values = edge_values.to(dtype=dtype)

        hidden = self.edge_norm(edge_values)
        hidden = self.edge_act(self.edge_proj(hidden))
        hidden = self.edge_dropout(hidden)

        return [masked_mean(hidden, edge_padding), masked_max(hidden, edge_padding)]

    def forward(self, receptor_residues=None, peptide_residues=None,
                receptor_lengths=None, peptide_lengths=None,
                contact_mask=None, edge_values=None, edge_padding=None):
        parts = []

        if self.use_sequence:
            parts.extend(self.sequence_features(
                receptor_residues, peptide_residues,
                receptor_lengths, peptide_lengths, contact_mask))

        if self.use_edges:
            parts.extend(self.edge_features(edge_values, edge_padding))

        features = torch.cat(parts, dim=-1)
        return self.classifier(features).squeeze(-1)
