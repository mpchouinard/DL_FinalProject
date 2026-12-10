# MINT + Arpeggio + DeepTMHMM GNN combined with AF2 pLDDT, 3D pocket geometry,
# and Arpeggio biophysical bond-type features.
#
# Improvements over src/mint_gnn.py (without touching existing files):
#   1. LayerNorm on edge_attr before GATv2 lin_edge and readout, fixing the
#      scale mismatch between ~1e-3 MINT attention weights and BatchNorm nodes.
#   2. Per-node self-loop mean fill (matching PyG GATv2Conv fill_value='mean')
#      instead of mini-batch global mean.
#   3. Direct edge readout (mean + max of normalized intermolecular edge hidden
#      states) alongside GNN global_mean_pool(nodes).
#   4. Un-LayerNormed 22-d pLDDT + 3D DeepTMHMM pocket geometry + bond-summary
#      scalars concatenated into the classifier head.

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.mint_gnn import ROLE_DIM, TOTAL_NODE_DIM, global_mean_pool
from src.mint_graph_features import EDGE_DIM, NODE_DIM
from src.mint_pairs import pair_key
from src.pdb_bond_features import EDGE_BOND_DIM, SCALAR_DIM, SUMMARY_BOND_DIM

TOTAL_SCALAR_DIM = SCALAR_DIM + SUMMARY_BOND_DIM


def build_mint_plddt_graph(
    receptor_name,
    peptide_name,
    mint_entry,
    deeptmhmm,
    bond_edges=None,
    use_bonds=True,
    donor_entry=None,
    rng=None,
):
    """Builds one pair's graph with MINT nodes/edges + optional 10-d bonds."""
    pep_feats = mint_entry["pep_feats"].astype(np.float32)
    gpcr_feats = mint_entry["gpcr_feats"].astype(np.float32)
    gpcr_indices = mint_entry["gpcr_indices"]
    edge_pairs = mint_entry["edge_pairs"]
    edge_feats = mint_entry["edge_feats"].astype(np.float32)

    if donor_entry is not None and rng is not None:
        # Scramble MINT node & edge chemistry from a random donor while preserving
        # graph topology, DeepTMHMM flags, and (if enabled) PDB bond types.
        donor_nodes = np.concatenate(
            [
                donor_entry["gpcr_feats"].astype(np.float32),
                donor_entry["pep_feats"].astype(np.float32),
            ],
            axis=0,
        )
        if len(donor_nodes) > 0:
            if len(gpcr_feats) > 0:
                gpcr_feats = donor_nodes[
                    rng.integers(0, len(donor_nodes), len(gpcr_feats))
                ]
            if len(pep_feats) > 0:
                pep_feats = donor_nodes[
                    rng.integers(0, len(donor_nodes), len(pep_feats))
                ]
        donor_edges = donor_entry["edge_feats"].astype(np.float32)
        if len(edge_feats) > 0:
            if len(donor_edges) > 0:
                edge_feats = donor_edges[
                    rng.integers(0, len(donor_edges), len(edge_feats))
                ]
            else:
                edge_feats = np.zeros_like(edge_feats)

    n_gpcr = len(gpcr_indices)
    n_pep = len(pep_feats)
    gpcr_roles = (
        deeptmhmm.flags_for(receptor_name, gpcr_indices)
        if deeptmhmm is not None
        else np.zeros((n_gpcr, ROLE_DIM), dtype=np.float32)
    )
    pep_roles = np.zeros((n_pep, ROLE_DIM), dtype=np.float32)
    pep_roles[:, 0] = 1.0

    gpcr_x = (
        np.concatenate([gpcr_feats, gpcr_roles], axis=1)
        if n_gpcr > 0
        else np.zeros((0, TOTAL_NODE_DIM), dtype=np.float32)
    )
    pep_x = (
        np.concatenate([pep_feats, pep_roles], axis=1)
        if n_pep > 0
        else np.zeros((0, TOTAL_NODE_DIM), dtype=np.float32)
    )
    x = np.concatenate([gpcr_x, pep_x], axis=0).astype(np.float32)

    edge_dim = EDGE_DIM + (EDGE_BOND_DIM if use_bonds else 0)
    r_lookup = {int(r): idx for idx, r in enumerate(gpcr_indices)}

    src_list = []
    dst_list = []
    attr_list = []
    inter_attrs = []

    if len(edge_pairs) > 0:
        if use_bonds:
            if bond_edges is not None and len(bond_edges) == len(edge_pairs):
                b_mat = bond_edges.astype(np.float32)
            else:
                b_mat = np.zeros((len(edge_pairs), EDGE_BOND_DIM), dtype=np.float32)
            full_edge_feats = np.concatenate([edge_feats, b_mat], axis=1)
        else:
            full_edge_feats = edge_feats

        for idx in range(len(edge_pairs)):
            r_raw = int(edge_pairs[idx, 0])
            p_raw = int(edge_pairs[idx, 1])
            if r_raw not in r_lookup or p_raw < 0 or p_raw >= n_pep:
                continue
            u = r_lookup[r_raw]
            v = n_gpcr + p_raw
            feat = full_edge_feats[idx]
            src_list.extend((u, v))
            dst_list.extend((v, u))
            attr_list.extend((feat, feat))
            inter_attrs.append(feat)

    if inter_attrs:
        inter_arr = np.stack(inter_attrs, axis=0).astype(np.float32)
        mean_inter = inter_arr.mean(axis=0).astype(np.float32)
    else:
        inter_arr = np.zeros((0, edge_dim), dtype=np.float32)
        mean_inter = np.zeros((edge_dim,), dtype=np.float32)

    if n_pep > 1:
        for p in range(n_pep - 1):
            u = n_gpcr + p
            v = n_gpcr + p + 1
            src_list.extend((u, v))
            dst_list.extend((v, u))
            attr_list.extend((mean_inter, mean_inter))

    if src_list:
        edge_index = np.stack([src_list, dst_list], axis=0).astype(np.int64)
        edge_attr = np.stack(attr_list, axis=0).astype(np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, edge_dim), dtype=np.float32)

    return {
        "x": torch.from_numpy(x),
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
        "inter_edges": torch.from_numpy(inter_arr),
    }


def build_mint_plddt_cache(
    pairs_df,
    mint_table,
    deeptmhmm,
    bond_table=None,
    use_bonds=True,
    shuffle_seed=None,
):
    """Pre-builds per-pair graph dicts keyed by pair_key(gpcr, peptide)."""
    donors = None
    rng = None
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        keys = sorted(mint_table.keys())
        order = rng.permutation(len(keys))
        donors = {keys[i]: keys[order[i]] for i in range(len(keys))}
        rng = np.random.default_rng(shuffle_seed + 1)

    graphs = {}
    receptors = pairs_df["GPCR name"].to_numpy()
    peptides = pairs_df["Peptide"].to_numpy()
    bond_table = bond_table or {}
    for row in range(len(pairs_df)):
        rec = str(receptors[row])
        pep = str(peptides[row])
        key = pair_key(rec, pep)
        if key in graphs or key not in mint_table:
            continue
        donor_entry = mint_table.get(donors.get(key, key)) if donors else None
        graphs[key] = build_mint_plddt_graph(
            receptor_name=rec,
            peptide_name=pep,
            mint_entry=mint_table[key],
            deeptmhmm=deeptmhmm,
            bond_edges=bond_table.get(key),
            use_bonds=use_bonds,
            donor_entry=donor_entry,
            rng=rng,
        )
    return graphs


def collate_mint_plddt_graphs(graph_list, device, edge_dim):
    """Collates graphs plus intermolecular edge indices for direct edge pooling."""
    xs = []
    edge_indices = []
    edge_attrs = []
    batches = []
    inter_edges = []
    inter_batches = []
    node_offset = 0

    for graph_id, g in enumerate(graph_list):
        n_nodes = g["x"].size(0)
        xs.append(g["x"])
        if g["edge_index"].size(1) > 0:
            edge_indices.append(g["edge_index"] + node_offset)
            edge_attrs.append(g["edge_attr"])
        batches.append(torch.full((n_nodes,), graph_id, dtype=torch.long))
        node_offset += n_nodes

        if g["inter_edges"].size(0) > 0:
            inter_edges.append(g["inter_edges"])
            inter_batches.append(
                torch.full((g["inter_edges"].size(0),), graph_id, dtype=torch.long)
            )

    x = torch.cat(xs, dim=0).to(device)
    batch = torch.cat(batches, dim=0).to(device)
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1).to(device)
        edge_attr = torch.cat(edge_attrs, dim=0).to(device)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.zeros((0, edge_dim), dtype=torch.float32, device=device)

    if inter_edges:
        inter_x = torch.cat(inter_edges, dim=0).to(device)
        inter_b = torch.cat(inter_batches, dim=0).to(device)
    else:
        inter_x = torch.zeros((0, edge_dim), dtype=torch.float32, device=device)
        inter_b = torch.zeros((0,), dtype=torch.long, device=device)

    return x, edge_index, edge_attr, batch, inter_x, inter_b


class PureGATv2ConvNorm(nn.Module):
    """GATv2Conv with per-node self-loop mean fill (matches PyG GATv2Conv)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        heads=10,
        dropout=0.3,
        edge_dim=EDGE_DIM,
        negative_slope=0.2,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.negative_slope = negative_slope

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_l.weight)
        nn.init.xavier_uniform_(self.lin_r.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        nn.init.zeros_(self.lin_l.bias)
        nn.init.zeros_(self.lin_r.bias)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_attr):
        n_nodes = x.size(0)
        h = self.heads
        d = self.out_channels

        x_l = self.lin_l(x).view(n_nodes, h, d)
        x_r = self.lin_r(x).view(n_nodes, h, d)

        # Per-node mean of incoming edge_attr for self-loops (zeros if isolated).
        loop_attr = torch.zeros(
            (n_nodes, self.edge_dim), device=x.device, dtype=x.dtype
        )
        if edge_attr.size(0) > 0:
            dst_orig = edge_index[1]
            loop_attr.index_add_(0, dst_orig, edge_attr)
            deg = torch.zeros((n_nodes, 1), device=x.device, dtype=x.dtype)
            deg.index_add_(
                0,
                dst_orig,
                torch.ones(
                    (dst_orig.size(0), 1), device=x.device, dtype=x.dtype
                ),
            )
            loop_attr = loop_attr / deg.clamp_min(1.0)

        loop_nodes = torch.arange(n_nodes, device=x.device, dtype=torch.long)
        loop_index = torch.stack([loop_nodes, loop_nodes], dim=0)
        all_edge_index = torch.cat([edge_index, loop_index], dim=1)
        all_edge_attr = torch.cat([edge_attr, loop_attr], dim=0)

        src = all_edge_index[0]
        dst = all_edge_index[1]

        e = self.lin_edge(all_edge_attr).view(-1, h, d)
        alpha_input = F.leaky_relu(
            x_l[src] + x_r[dst] + e, negative_slope=self.negative_slope
        )
        logits = (alpha_input * self.att).sum(dim=-1)

        max_per_dst = torch.full(
            (n_nodes, h), float("-inf"), device=logits.device, dtype=logits.dtype
        )
        max_per_dst.scatter_reduce_(
            0, dst.unsqueeze(-1).expand(-1, h), logits, reduce="amax", include_self=True
        )
        exp_logits = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros((n_nodes, h), device=logits.device, dtype=logits.dtype)
        denom.index_add_(0, dst, exp_logits)
        alpha = exp_logits / denom[dst].clamp_min(1e-12)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        messages = x_l[src] * alpha.unsqueeze(-1)
        out = torch.zeros((n_nodes, h, d), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, messages)
        return out.mean(dim=1) + self.bias


def _pool_edge_mean_max(inter_hidden, inter_batch, n_graphs):
    dim = inter_hidden.size(1)
    mean_out = torch.zeros(
        (n_graphs, dim), device=inter_hidden.device, dtype=inter_hidden.dtype
    )
    max_out = torch.full(
        (n_graphs, dim),
        float("-inf"),
        device=inter_hidden.device,
        dtype=inter_hidden.dtype,
    )
    if inter_hidden.size(0) == 0:
        return torch.cat([mean_out, torch.zeros_like(mean_out)], dim=-1)

    mean_out.index_add_(0, inter_batch, inter_hidden)
    counts = torch.zeros(
        (n_graphs, 1), device=inter_hidden.device, dtype=inter_hidden.dtype
    )
    counts.index_add_(
        0,
        inter_batch,
        torch.ones(
            (inter_hidden.size(0), 1),
            device=inter_hidden.device,
            dtype=inter_hidden.dtype,
        ),
    )
    has_edges = (counts.squeeze(-1) > 0).unsqueeze(-1)
    mean_out = mean_out / counts.clamp_min(1.0)

    max_out.scatter_reduce_(
        0,
        inter_batch.unsqueeze(-1).expand(-1, dim),
        inter_hidden,
        reduce="amax",
        include_self=True,
    )
    max_out = torch.where(has_edges, max_out, torch.zeros_like(max_out))
    return torch.cat([mean_out, max_out], dim=-1)


class MintPLDDTGNN(nn.Module):
    """GNN with normalized MINT edges, direct edge pooling, and pLDDT/geom branch."""

    def __init__(
        self,
        in_channels=TOTAL_NODE_DIM,
        edge_dim=EDGE_DIM + EDGE_BOND_DIM,
        scalar_dim=TOTAL_SCALAR_DIM,
        hidden_channels=128,
        heads=8,
        dropout=0.3,
        out_channels=1,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.scalar_dim = scalar_dim

        self.node_norm = nn.BatchNorm1d(in_channels)
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.conv1 = PureGATv2ConvNorm(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.edge_readout = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        head_in = 3 * hidden_channels  # GNN node pool + edge mean + edge max
        if scalar_dim > 0:
            self.scalar_proj = nn.Sequential(
                nn.Linear(scalar_dim, 32),
                nn.GELU(),
            )
            head_in += scalar_dim + 32
        else:
            self.scalar_proj = None

        self.classifier = nn.Sequential(
            nn.Linear(head_in, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        batch,
        inter_x,
        inter_batch,
        scalar_values=None,
    ):
        n_graphs = int(batch.max().item()) + 1
        x_norm = self.node_norm(x)
        e_norm = self.edge_norm(edge_attr) if edge_attr.size(0) > 0 else edge_attr
        node_repr = F.relu(self.conv1(x_norm, edge_index, e_norm))
        node_pool = global_mean_pool(node_repr, batch)

        if inter_x.size(0) > 0:
            inter_h = self.edge_readout(self.edge_norm(inter_x))
        else:
            inter_h = torch.zeros(
                (0, self.edge_readout[0].out_features),
                device=x.device,
                dtype=x.dtype,
            )
        edge_pool = _pool_edge_mean_max(inter_h, inter_batch, n_graphs)

        parts = [node_pool, edge_pool]
        if self.scalar_proj is not None and scalar_values is not None:
            parts.append(scalar_values)
            parts.append(self.scalar_proj(scalar_values))

        out = self.classifier(torch.cat(parts, dim=-1))
        if self.out_channels == 1:
            return out.squeeze(-1)
        return out


class PLDDTGeomMLP(nn.Module):
    """Baseline using ONLY the 22-d pLDDT, 3D pocket geometry, and bond summary."""

    def __init__(self, scalar_dim=TOTAL_SCALAR_DIM, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.out_channels = 1
        self.net = nn.Sequential(
            nn.Linear(scalar_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, scalar_values):
        return self.net(scalar_values).squeeze(-1)
