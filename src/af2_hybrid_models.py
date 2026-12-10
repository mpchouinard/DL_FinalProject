# Upgraded AF2 pair-representation architectures and tabular GBDT features.
#
# Combines:
#   1. DeorphaNN AF2 pair representations (edges from pair_features.h5,
#      nodes from node_features.h5)
#   2. 12-d confidence + 3D DeepTMHMM pocket geometry scalars
#   3. 10-d per-edge + 10-d summary Arpeggio biophysical bond-type features
#      (from src.pdb_bond_features)
#
# Includes:
#   - AF2HybridNet: multi-head attention pooling over [AF2 edge || bond]
#     vectors + masked_max + node branch + un-LayerNormed confidence/geometry
#     scalars, supporting both binary focal loss and 2-logit gpcrweight CE.
#   - build_tabular_features: fixed-width 1046-d feature matrix (including
#     distance-weighted edge pooling and edge spread) for GBDT ensembles.

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.contact_attention import masked_mean
from src.mint_pairs import pair_key
from src.pair_feature_model import FEATURE_DIM, NODE_BLOCKS, masked_max
from src.pdb_bond_features import EDGE_BOND_DIM, SCALAR_DIM, SUMMARY_BOND_DIM


class HybridEdgeBuilder:
    """Pads per-pair [AF2 edge (128) || bond type (10)] tensors per batch."""

    def __init__(self, edge_table, bond_table=None, device="cpu", use_bonds=True):
        self.edge_table = edge_table
        self.bond_table = bond_table or {}
        self.device = device
        self.use_bonds = use_bonds
        self.edge_dim = FEATURE_DIM + (EDGE_BOND_DIM if use_bonds else 0)

    def build(self, receptor_names, peptide_names):
        blocks = []
        counts = []
        for rec, pep in zip(receptor_names, peptide_names):
            key = pair_key(rec, pep)
            if key in self.edge_table:
                af2 = np.asarray(self.edge_table[key][0], dtype=np.float32)
            else:
                af2 = np.zeros((0, FEATURE_DIM), dtype=np.float32)

            if self.use_bonds:
                n = len(af2)
                bonds = self.bond_table.get(key)
                if bonds is not None and len(bonds) == n:
                    b_arr = np.asarray(bonds, dtype=np.float32)
                else:
                    b_arr = np.zeros((n, EDGE_BOND_DIM), dtype=np.float32)
                combined = np.concatenate([af2, b_arr], axis=1)
            else:
                combined = af2

            blocks.append(combined)
            counts.append(len(combined))

        width = max(max(counts), 1)
        padded = torch.zeros(
            (len(blocks), width, self.edge_dim),
            dtype=torch.float32,
            device=self.device,
        )
        padding = torch.ones(
            (len(blocks), width), dtype=torch.bool, device=self.device
        )
        for idx, blk in enumerate(blocks):
            sz = counts[idx]
            if sz == 0:
                continue
            padded[idx, :sz, :] = torch.as_tensor(
                blk, dtype=torch.float32, device=self.device
            )
            padding[idx, :sz] = False
        return padded, padding


class ScalarFeatureBuilder:
    """Packs fixed-width per-pair scalar vectors (12-d geom/pLDDT + 10-d bonds)."""

    def __init__(
        self,
        scalars_table=None,
        summary_table=None,
        device="cpu",
        use_scalars=True,
        use_bond_summary=True,
    ):
        self.scalars_table = scalars_table or {}
        self.summary_table = summary_table or {}
        self.device = device
        self.use_scalars = use_scalars
        self.use_bond_summary = use_bond_summary
        self.dim = (SCALAR_DIM if use_scalars else 0) + (
            SUMMARY_BOND_DIM if use_bond_summary else 0
        )

    def build(self, receptor_names, peptide_names):
        if self.dim == 0:
            return None
        out = np.zeros((len(receptor_names), self.dim), dtype=np.float32)
        for idx, (rec, pep) in enumerate(zip(receptor_names, peptide_names)):
            key = pair_key(rec, pep)
            offset = 0
            if self.use_scalars:
                vec = self.scalars_table.get(key)
                if vec is not None:
                    out[idx, offset : offset + SCALAR_DIM] = vec
                offset += SCALAR_DIM
            if self.use_bond_summary:
                vec = self.summary_table.get(key)
                if vec is not None:
                    out[idx, offset : offset + SUMMARY_BOND_DIM] = vec
        return torch.as_tensor(out, dtype=torch.float32, device=self.device)


class MultiHeadEdgePool(nn.Module):
    """Multi-head attention pooling over contact edges + masked max + masked mean."""

    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.attn_scores = nn.Linear(embed_dim, num_heads)

    def forward(self, hidden, edge_padding):
        # hidden: (B, E, D), edge_padding: (B, E) True where padded
        bsz, n_edges, _ = hidden.shape
        empty = edge_padding.all(dim=1, keepdim=True)  # (B, 1)

        scores = self.attn_scores(hidden)  # (B, E, H)
        scores = scores.masked_fill(edge_padding.unsqueeze(-1), float("-inf"))
        scores = torch.where(
            empty.unsqueeze(-1).expand_as(scores),
            torch.zeros_like(scores),
            scores,
        )
        weights = torch.softmax(scores, dim=1)  # (B, E, H)

        reshaped = hidden.view(bsz, n_edges, self.num_heads, self.head_dim)
        attn_pooled = (reshaped * weights.unsqueeze(-1)).sum(dim=1)  # (B, H, d_h)
        attn_pooled = attn_pooled.reshape(bsz, -1)
        attn_pooled = torch.where(
            empty, torch.zeros_like(attn_pooled), attn_pooled
        )

        return torch.cat(
            [
                attn_pooled,
                masked_mean(hidden, edge_padding),
                masked_max(hidden, edge_padding),
            ],
            dim=-1,
        )


class AF2HybridNet(nn.Module):
    """Upgraded AF2 node+edge+bond+geometry neural classifier."""

    def __init__(
        self,
        edge_dim=FEATURE_DIM + EDGE_BOND_DIM,
        scalar_dim=SCALAR_DIM + SUMMARY_BOND_DIM,
        embed_dim=128,
        num_heads=4,
        hidden_dim=128,
        dropout=0.2,
        use_multihead_pool=True,
        out_channels=1,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.scalar_dim = scalar_dim
        self.use_multihead_pool = use_multihead_pool

        self.edge_norm = nn.LayerNorm(edge_dim)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        if use_multihead_pool:
            self.edge_pool = MultiHeadEdgePool(embed_dim, num_heads=num_heads)
            edge_out_dim = 3 * embed_dim
        else:
            self.edge_pool = None
            edge_out_dim = 2 * embed_dim

        node_in_dim = NODE_BLOCKS * FEATURE_DIM
        self.node_norm = nn.LayerNorm(node_in_dim)
        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        total_in = edge_out_dim + embed_dim
        if scalar_dim > 0:
            self.scalar_proj = nn.Sequential(
                nn.Linear(scalar_dim, 32),
                nn.GELU(),
            )
            total_in += scalar_dim + 32
        else:
            self.scalar_proj = None

        self.classifier = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_channels),
        )

    def forward(self, edge_values, edge_padding, node_values, scalar_values=None):
        e_hidden = self.edge_proj(self.edge_norm(edge_values))
        if self.use_multihead_pool:
            edge_repr = self.edge_pool(e_hidden, edge_padding)
        else:
            edge_repr = torch.cat(
                [
                    masked_mean(e_hidden, edge_padding),
                    masked_max(e_hidden, edge_padding),
                ],
                dim=-1,
            )

        node_repr = self.node_proj(self.node_norm(node_values))
        parts = [edge_repr, node_repr]
        if self.scalar_proj is not None and scalar_values is not None:
            parts.append(scalar_values)
            parts.append(self.scalar_proj(scalar_values))

        out = self.classifier(torch.cat(parts, dim=-1))
        if self.out_channels == 1:
            return out.squeeze(-1)
        return out


def build_tabular_matrix(
    pairs_df,
    edge_table,
    node_table,
    scalars_table=None,
    summary_table=None,
    edge_bonds_table=None,
):
    """Builds fixed-width 1046-d tabular feature matrix for GBDT models."""
    scalars_table = scalars_table or {}
    summary_table = summary_table or {}
    edge_bonds_table = edge_bonds_table or {}

    # 512 (nodes) + 4*128 (edge mean/max/std/dist-weighted) + 12 (scalars) + 10 (bonds)
    total_dim = (
        NODE_BLOCKS * FEATURE_DIM
        + 4 * FEATURE_DIM
        + SCALAR_DIM
        + SUMMARY_BOND_DIM
    )
    n_rows = len(pairs_df)
    matrix = np.zeros((n_rows, total_dim), dtype=np.float32)

    receptors = pairs_df["GPCR name"].to_numpy()
    peptides = pairs_df["Peptide"].to_numpy()

    for row in range(n_rows):
        key = pair_key(str(receptors[row]), str(peptides[row]))
        col = 0

        # 512-d AF2 node pools
        node_blk = node_table.get(key)
        if node_blk is not None:
            matrix[row, col : col + NODE_BLOCKS * FEATURE_DIM] = (
                np.asarray(node_blk, dtype=np.float32).reshape(-1)
            )
        col += NODE_BLOCKS * FEATURE_DIM

        # 512-d AF2 edge statistics
        edge_entry = edge_table.get(key)
        if edge_entry is not None and len(edge_entry[0]) > 0:
            af2 = np.asarray(edge_entry[0], dtype=np.float32)
            matrix[row, col : col + FEATURE_DIM] = af2.mean(axis=0)
            matrix[row, col + FEATURE_DIM : col + 2 * FEATURE_DIM] = af2.max(axis=0)
            matrix[row, col + 2 * FEATURE_DIM : col + 3 * FEATURE_DIM] = af2.std(
                axis=0
            )

            bonds = edge_bonds_table.get(key)
            if bonds is not None and len(bonds) == len(af2):
                w = np.asarray(bonds[:, 8], dtype=np.float32)
                w_sum = float(w.sum())
                if w_sum > 1e-8:
                    weighted = (af2 * w[:, None]).sum(axis=0) / w_sum
                else:
                    weighted = af2.mean(axis=0)
            else:
                weighted = af2.mean(axis=0)
            matrix[row, col + 3 * FEATURE_DIM : col + 4 * FEATURE_DIM] = weighted
        col += 4 * FEATURE_DIM

        sc = scalars_table.get(key)
        if sc is not None:
            matrix[row, col : col + SCALAR_DIM] = sc
        col += SCALAR_DIM

        sm = summary_table.get(key)
        if sm is not None:
            matrix[row, col : col + SUMMARY_BOND_DIM] = sm

    return matrix
