# DeorphaNN's Arpeggio + DeepTMHMM graph neural network using MINT features.
#
# Replicates DeorphaNN's graph construction (DeorphaNN_training.ipynb Cell 37)
# and PeptideGNN architecture (Cell 44: BatchNorm -> 10-head GATv2Conv ->
# ReLU -> global_mean_pool -> Dropout -> Linear), swapping AF2 pair-rep
# node/edge tensors for MINT per-residue hidden states (1280-d) +
# DeepTMHMM pocket/ECL flags (3-d) and MINT cross-chain attention edge
# weights (660-d = 33 layers x 20 heads).
#
# Implemented in pure PyTorch (no torch_geometric dependency required).

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.mint_graph_features import EDGE_DIM, NODE_DIM
from src.mint_pairs import pair_key

ROLE_DIM = 3  # [is_peptide, is_deeptmhmm_pocket, is_deeptmhmm_ecl]
TOTAL_NODE_DIM = NODE_DIM + ROLE_DIM


class DeepTMHMMMaskLookup:
    """Looks up per-residue DeepTMHMM pocket and ECL boolean arrays per GPCR."""

    def __init__(self, pockets):
        self.pocket = {}
        self.ecl = {}
        self.ecl_or_pocket = {}
        names = pockets["names"]
        lengths = pockets["lengths"]
        for row, name in enumerate(names):
            length = int(lengths[row])
            self.pocket[name] = pockets["pocket"][row, :length]
            self.ecl[name] = pockets["ecl"][row, :length]
            self.ecl_or_pocket[name] = pockets["ecl_or_pocket"][row, :length]

    def flags_for(self, gpcr_name, gpcr_indices):
        if len(gpcr_indices) == 0:
            return np.zeros((0, ROLE_DIM), dtype=np.float32)

        pocket_mask = self.pocket.get(gpcr_name)
        ecl_mask = self.ecl.get(gpcr_name)

        flags = np.zeros((len(gpcr_indices), ROLE_DIM), dtype=np.float32)
        if pocket_mask is not None:
            valid = gpcr_indices < len(pocket_mask)
            flags[valid, 1] = pocket_mask[gpcr_indices[valid]].astype(np.float32)
        if ecl_mask is not None:
            valid = gpcr_indices < len(ecl_mask)
            flags[valid, 2] = ecl_mask[gpcr_indices[valid]].astype(np.float32)
        return flags

    def filter_contacts(self, gpcr_name, edge_pairs, edge_feats):
        """Restricts Arpeggio edges to GPCR residues in DeepTMHMM ecl_or_pocket."""
        if len(edge_pairs) == 0:
            return edge_pairs, edge_feats
        keep_mask = self.ecl_or_pocket.get(gpcr_name)
        if keep_mask is None:
            return edge_pairs, edge_feats
        r_idx = edge_pairs[:, 0]
        valid = (r_idx >= 0) & (r_idx < len(keep_mask))
        keep = np.zeros(len(r_idx), dtype=bool)
        keep[valid] = keep_mask[r_idx[valid]]
        return edge_pairs[keep], edge_feats[keep]


def build_pair_graph(
    receptor_name,
    peptide_name,
    entry,
    deeptmhmm,
    pocket_only=False,
    donor_entry=None,
    rng=None,
):
    """Builds one pair's Arpeggio + DeepTMHMM graph tensors (CPU numpy/torch)."""
    pep_feats = entry["pep_feats"].astype(np.float32)
    gpcr_feats = entry["gpcr_feats"].astype(np.float32)
    gpcr_indices = entry["gpcr_indices"]
    edge_pairs = entry["edge_pairs"]
    edge_feats = entry["edge_feats"].astype(np.float32)

    if pocket_only and deeptmhmm is not None:
        edge_pairs, edge_feats = deeptmhmm.filter_contacts(
            receptor_name, edge_pairs, edge_feats
        )
        if len(edge_pairs) > 0:
            kept_r = np.unique(edge_pairs[:, 0])
            pos_map = {int(r): i for i, r in enumerate(gpcr_indices)}
            take = [pos_map[int(r)] for r in kept_r if int(r) in pos_map]
            gpcr_indices = gpcr_indices[take]
            gpcr_feats = gpcr_feats[take]
        else:
            gpcr_indices = np.zeros((0,), dtype=np.int32)
            gpcr_feats = np.zeros((0, NODE_DIM), dtype=np.float32)

    if donor_entry is not None and rng is not None:
        # Shuffled control: preserve graph size/topology & DeepTMHMM flags,
        # scramble MINT node & edge chemistry from a random donor complex.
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

    if deeptmhmm is not None:
        gpcr_roles = deeptmhmm.flags_for(receptor_name, gpcr_indices)
    else:
        gpcr_roles = np.zeros((n_gpcr, ROLE_DIM), dtype=np.float32)

    pep_roles = np.zeros((n_pep, ROLE_DIM), dtype=np.float32)
    pep_roles[:, 0] = 1.0  # is_peptide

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

    # Map local GPCR node id 0..n_gpcr-1 and peptide node id n_gpcr..n_gpcr+n_pep-1.
    r_lookup = {int(r): idx for idx, r in enumerate(gpcr_indices)}
    src_list = []
    dst_list = []
    attr_list = []

    if len(edge_pairs) > 0:
        inter_src = []
        inter_dst = []
        inter_attr = []
        for idx in range(len(edge_pairs)):
            r_raw = int(edge_pairs[idx, 0])
            p_raw = int(edge_pairs[idx, 1])
            if r_raw not in r_lookup or p_raw < 0 or p_raw >= n_pep:
                continue
            u = r_lookup[r_raw]
            v = n_gpcr + p_raw
            feat = edge_feats[idx]
            # Undirected intermolecular edge (both directions, same as DeorphaNN).
            inter_src.extend((u, v))
            inter_dst.extend((v, u))
            inter_attr.extend((feat, feat))

        if inter_attr:
            mean_inter = np.mean(np.stack(inter_attr, axis=0), axis=0).astype(
                np.float32
            )
            src_list.extend(inter_src)
            dst_list.extend(inter_dst)
            attr_list.extend(inter_attr)
        else:
            mean_inter = np.zeros((EDGE_DIM,), dtype=np.float32)
    else:
        mean_inter = np.zeros((EDGE_DIM,), dtype=np.float32)

    # Intramolecular sequential peptide edges assigned mean intermolecular attr.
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
        edge_attr = np.zeros((0, EDGE_DIM), dtype=np.float32)

    return {
        "x": torch.from_numpy(x),
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
    }


def build_graph_cache(
    pairs_df,
    mint_table,
    deeptmhmm,
    pocket_only=False,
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
    for row in range(len(pairs_df)):
        rec = str(receptors[row])
        pep = str(peptides[row])
        key = pair_key(rec, pep)
        if key in graphs:
            continue
        if key not in mint_table:
            continue
        donor_entry = None
        if donors is not None:
            donor_entry = mint_table.get(donors.get(key, key))
        graphs[key] = build_pair_graph(
            receptor_name=rec,
            peptide_name=pep,
            entry=mint_table[key],
            deeptmhmm=deeptmhmm,
            pocket_only=pocket_only,
            donor_entry=donor_entry,
            rng=rng,
        )
    return graphs


def collate_graphs(graph_list, device):
    """Batches disjoint pair graphs into one disconnected graph tensor tuple."""
    xs = []
    edge_indices = []
    edge_attrs = []
    batches = []
    node_offset = 0

    for graph_id, graph in enumerate(graph_list):
        n_nodes = graph["x"].size(0)
        xs.append(graph["x"])
        if graph["edge_index"].size(1) > 0:
            edge_indices.append(graph["edge_index"] + node_offset)
            edge_attrs.append(graph["edge_attr"])
        batches.append(torch.full((n_nodes,), graph_id, dtype=torch.long))
        node_offset += n_nodes

    x = torch.cat(xs, dim=0).to(device)
    batch = torch.cat(batches, dim=0).to(device)
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1).to(device)
        edge_attr = torch.cat(edge_attrs, dim=0).to(device)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.zeros(
            (0, EDGE_DIM), dtype=torch.float32, device=device
        )
    return x, edge_index, edge_attr, batch


class PureGATv2Conv(nn.Module):
    """Pure-PyTorch GATv2Conv matching PyG's edge-aware multi-head attention."""

    def __init__(
        self,
        in_channels,
        out_channels,
        heads=10,
        concat=False,
        dropout=0.5,
        edge_dim=EDGE_DIM,
        negative_slope=0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.negative_slope = negative_slope

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        final_dim = heads * out_channels if concat else out_channels
        self.bias = nn.Parameter(torch.zeros(final_dim))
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

        # Add self-loops with mean edge_attr (matches PyG GATv2Conv fill_value='mean').
        loop_nodes = torch.arange(n_nodes, device=x.device, dtype=torch.long)
        loop_index = torch.stack([loop_nodes, loop_nodes], dim=0)
        if edge_attr.size(0) > 0:
            mean_attr = edge_attr.mean(dim=0, keepdim=True).expand(n_nodes, -1)
        else:
            mean_attr = torch.zeros(
                (n_nodes, self.edge_dim), device=x.device, dtype=x.dtype
            )

        all_edge_index = torch.cat([edge_index, loop_index], dim=1)
        all_edge_attr = torch.cat([edge_attr, mean_attr], dim=0)

        src = all_edge_index[0]
        dst = all_edge_index[1]

        e = self.lin_edge(all_edge_attr).view(-1, h, d)
        alpha_input = F.leaky_relu(
            x_l[src] + x_r[dst] + e, negative_slope=self.negative_slope
        )
        logits = (alpha_input * self.att).sum(dim=-1)  # (E_total, H)

        max_per_dst = torch.full(
            (n_nodes, h), float("-inf"), device=logits.device, dtype=logits.dtype
        )
        max_per_dst.scatter_reduce_(
            0, dst.unsqueeze(-1).expand(-1, h), logits, reduce="amax", include_self=True
        )
        exp_logits = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros(
            (n_nodes, h), device=logits.device, dtype=logits.dtype
        )
        denom.index_add_(0, dst, exp_logits)
        alpha = exp_logits / denom[dst].clamp_min(1e-12)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        messages = x_l[src] * alpha.unsqueeze(-1)
        out = torch.zeros((n_nodes, h, d), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, messages)

        if self.concat:
            out = out.reshape(n_nodes, h * d)
        else:
            out = out.mean(dim=1)
        return out + self.bias


def global_mean_pool(x, batch):
    n_graphs = int(batch.max().item()) + 1
    out = torch.zeros((n_graphs, x.size(1)), device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, x)
    counts = torch.zeros((n_graphs, 1), device=x.device, dtype=x.dtype)
    counts.index_add_(
        0, batch, torch.ones((x.size(0), 1), device=x.device, dtype=x.dtype)
    )
    return out / counts.clamp_min(1.0)


class MintPeptideGNN(nn.Module):
    """DeorphaNN PeptideGNN (BatchNorm -> GATv2Conv -> ReLU -> MeanPool -> Linear)."""

    def __init__(
        self,
        in_channels=TOTAL_NODE_DIM,
        hidden_channels=64,
        edge_dim=EDGE_DIM,
        heads=10,
        gat_dropout=0.5,
        final_dropout=0.5,
        out_channels=2,
    ):
        super().__init__()
        self.final_dropout = final_dropout
        self.out_channels = out_channels
        self.norm = nn.BatchNorm1d(in_channels)
        self.conv1 = PureGATv2Conv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            concat=False,
            dropout=gat_dropout,
            edge_dim=edge_dim,
        )
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.norm(x)
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=self.final_dropout, training=self.training)
        return self.lin(x)

