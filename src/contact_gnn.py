# Message passing over the Arpeggio contact graph.
#
# This is the architecture DeorphaNN uses and we never had. Their
# network is a GATv2 layer with 10 heads over a graph whose nodes are
# interface residues and whose edges are the interatomic contacts.
# Every arm we ran before this one pooled the edges and threw the
# graph away.
#
# Written by hand rather than with torch_geometric. The graphs here
# are tiny, about 28 nodes and 30 edges a pair, so the only thing PyG
# would add is a CUDA wheel that has to match the torch build exactly.
# That is not a dependency worth debugging the night before a deadline.
#
# Graph layout per pair. Receptor contact residues and peptide contact
# residues become one node set, with a learned type vector telling the
# two apart. Each contact becomes an edge in both directions, carrying
# the 128 wide pair representation vector for that residue pair. A
# batch is every pair's graph concatenated, with a graph id per node,
# which is the standard way to batch variable sized graphs without
# padding.

import numpy as np
import torch
from torch import nn

from src.mint_pairs import pair_key

# Six pLDDT scalars a pair, from src.confidence_features.
CONFIDENCE_DIM = 6

FEATURE_DIM = 128
# Packs a (receptor residue, peptide residue) pair into one
# integer for matching. Receptors run to about 540 residues and
# peptides to 37, so this stride cannot collide.
PAIR_STRIDE = 100000

RECEPTOR_TYPE = 0
PEPTIDE_TYPE = 1
NODE_TYPES = 2


# Softmax over the edges that share a destination node.
#
# A plain softmax would normalise over the whole batch, which would
# let one pair's contacts compete with another pair's. The max is
# subtracted per group first, because exp of a large score overflows
# in float32 and gives NaN.
def segment_softmax(scores, index, count):
    width = scores.size(-1)

    highest = torch.full((count, width), float("-inf"),
                         device=scores.device, dtype=scores.dtype)
    highest = highest.index_reduce(
        0, index, scores, "amax", include_self=True)

    # A node with no incoming edge keeps -inf, which would poison the
    # subtraction. Those nodes are never read, but the arithmetic
    # still runs, so give them a harmless value.
    highest = torch.where(torch.isfinite(highest),
                          highest, torch.zeros_like(highest))

    shifted = torch.exp(scores - highest.index_select(0, index))

    total = torch.zeros((count, width), device=scores.device,
                        dtype=scores.dtype)
    total = total.index_add(0, index, shifted)
    total = total.clamp(min=1e-16)

    return shifted / total.index_select(0, index)


# One attention layer. Scores come from the source node, the
# destination node and the edge together, which is what makes this
# GATv2 style rather than the original GAT. The edge vector matters
# here more than usual, because the edge is the pair representation
# and the earlier arms showed that is where the signal lives.
class ContactAttention(nn.Module):
    def __init__(self, hidden_dim, edge_dim, heads, dropout):
        super().__init__()

        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.message = nn.Linear(2 * hidden_dim + edge_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, heads)
        self.value = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.activation = nn.LeakyReLU(0.2)
        self.update = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, edge_index, edge_values):
        source = edge_index[0]
        target = edge_index[1]

        from_node = hidden.index_select(0, source)
        to_node = hidden.index_select(0, target)

        joined = torch.cat([from_node, to_node, edge_values], dim=-1)
        scores = self.score(self.activation(self.message(joined)))
        weights = segment_softmax(scores, target, hidden.size(0))

        carried = self.value(torch.cat([from_node, edge_values], dim=-1))
        carried = carried.view(-1, self.heads, self.head_dim)
        carried = carried * weights.unsqueeze(-1)
        carried = carried.reshape(-1, self.heads * self.head_dim)

        gathered = torch.zeros_like(hidden)
        gathered = gathered.index_add(0, target, carried)

        # Residual, so a node with no edges still carries its own
        # features forward instead of being zeroed out.
        return self.norm(hidden + self.dropout(self.update(gathered)))


# Mean and max over the nodes of each graph. Graphs with no nodes come
# back as zeros rather than as negative infinity.
def pool_graphs(hidden, graph_id, count):
    width = hidden.size(-1)

    totals = torch.zeros((count, width), device=hidden.device,
                         dtype=hidden.dtype)
    totals = totals.index_add(0, graph_id, hidden)

    sizes = torch.zeros((count, 1), device=hidden.device, dtype=hidden.dtype)
    ones = torch.ones((hidden.size(0), 1), device=hidden.device,
                      dtype=hidden.dtype)
    sizes = sizes.index_add(0, graph_id, ones)
    averaged = totals / sizes.clamp(min=1.0)

    highest = torch.full((count, width), float("-inf"),
                         device=hidden.device, dtype=hidden.dtype)
    highest = highest.index_reduce(0, graph_id, hidden, "amax",
                                   include_self=True)
    highest = torch.where(torch.isfinite(highest),
                          highest, torch.zeros_like(highest))

    return torch.cat([averaged, highest], dim=-1)


class ContactGNN(nn.Module):
    def __init__(self, mode="gnn", node_dim=FEATURE_DIM,
                 edge_dim=FEATURE_DIM, hidden_dim=128, heads=4,
                 layers=2, readout_dim=64, dropout=0.1,
                 extra_node_dim=0, extra_edge_dim=0):
        super().__init__()

        self.mode = mode
        self.use_mint = mode in ("gnnmint", "gnnall", "gnnfull")
        self.use_mint_edges = mode in ("gnnall", "gnnfull")

        # Duck types the pooled arms so the comparison harness can
        # drive this model with the same code path.
        self.use_sequence = False
        self.use_contacts = False
        self.use_edges = False
        self.use_edge_attention = False
        self.use_count = False
        self.use_nodes = False

        # pLDDT joins at the readout, not at the nodes. It is one
        # measurement for the whole complex, so putting it on every
        # node would repeat the same six numbers across the graph and
        # let message passing smear them. The harness fills
        # confidence_values whenever this is True.
        self.use_confidence = mode == "gnnfull"
        self.needs_edge_batch = False
        self.use_graph = True

        # The batch builder always lays a node out as
        #
        #     [ AlphaFold 128 | MINT 1280 ]
        #
        # and an edge as [ AlphaFold 128 | MINT attention 660 ], so
        # every arm can share one builder and one cache. An arm that
        # does not want MINT slices it off here instead of making the
        # builder produce a second copy of the batch. The AlphaFold
        # block comes first precisely so that slice is a prefix.
        width = node_dim
        if self.use_mint:
            width = width + extra_node_dim
        self.node_width = width

        edge_width = edge_dim
        if self.use_mint_edges:
            edge_width = edge_width + extra_edge_dim
        self.edge_width = edge_width

        self.node_proj = nn.Linear(width, hidden_dim)
        self.node_type = nn.Embedding(NODE_TYPES, hidden_dim)
        self.edge_norm = nn.LayerNorm(edge_width)

        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(
                ContactAttention(hidden_dim, edge_width, heads, dropout))

        readout_width = 2 * hidden_dim
        if self.use_confidence:
            readout_width = readout_width + CONFIDENCE_DIM

        self.classifier = nn.Sequential(
            nn.Linear(readout_width, readout_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(readout_dim, 1),
        )

    def forward(self, graph_batch=None, confidence_values=None,
                **ignored):
        nodes = graph_batch["nodes"]
        node_types = graph_batch["node_types"]
        graph_id = graph_batch["graph_id"]
        edge_index = graph_batch["edge_index"]
        edge_values = graph_batch["edge_values"]
        count = graph_batch["count"]

        # Take only the prefix this arm was built for. A batch always
        # carries MINT when the cache is loaded, so the gnn arm has to
        # cut it away or it feeds 1408 columns to a 128 wide layer.
        if nodes.shape[1] > self.node_width:
            nodes = nodes[:, :self.node_width]
        if edge_values.shape[1] > self.edge_width:
            edge_values = edge_values[:, :self.edge_width]

        hidden = self.node_proj(nodes) + self.node_type(node_types)
        edges = self.edge_norm(edge_values)

        for layer in self.layers:
            hidden = layer(hidden, edge_index, edges)

        pooled = pool_graphs(hidden, graph_id, count)

        if self.use_confidence:
            # No LayerNorm and no projection on these six, for the
            # same reason the pooled confonly arm leaves them raw.
            # Normalising across six features would centre each pair
            # on its own mean and throw away the absolute pLDDT level,
            # which is the part that separates agonists.
            if confidence_values is None:
                confidence_values = torch.zeros(
                    (pooled.shape[0], CONFIDENCE_DIM),
                    dtype=pooled.dtype, device=pooled.device)
            pooled = torch.cat([pooled, confidence_values], dim=1)

        return self.classifier(pooled).squeeze(-1)


# Assembles one batch of graphs from the caches.
#
# The node cache stores which residue each node came from, and the
# edge cache stores contacts as residue numbers. Those two have to be
# joined, because a message passing layer indexes nodes by position in
# the batch, not by residue number. rec_ids and pep_ids come out of
# np.unique so they are sorted, which is what makes searchsorted the
# right tool for the remap.
#
# Pairs missing from either cache contribute a single empty node so
# that every graph in the batch has at least one. Without that the
# pooling step divides by zero and the whole batch goes to NaN.
class GraphBatchBuilder:
    def __init__(self, node_table, edge_table, device="cpu",
                 mint_table=None, feature_dim=FEATURE_DIM):
        self.node_table = node_table
        self.edge_table = edge_table
        self.mint_table = mint_table
        self.device = device
        self.feature_dim = feature_dim

        self.mint_dim = 0
        self.mint_edge_dim = 0
        if mint_table is not None:
            for key in mint_table:
                block = np.asarray(mint_table[key]["rec"])
                if block.ndim == 2:
                    self.mint_dim = int(block.shape[1])
                    break
            for key in mint_table:
                entry = mint_table[key]
                if "edge_feats" not in entry:
                    break
                block = np.asarray(entry["edge_feats"])
                if block.ndim == 2:
                    self.mint_edge_dim = int(block.shape[1])
                    break

        self.edge_dim = self.feature_dim + self.mint_edge_dim

    # MINT attention rows for the contacts this pair's edges came from.
    #
    # Both edge lists come from the same Arpeggio contacts, so they
    # hold the same pairs, but nothing guarantees the same order. They
    # are matched on the (receptor, peptide) pair itself, packed into
    # one integer so searchsorted can do the work. A contact MINT has
    # no attention row for falls back to zeros.
    def mint_edge_rows(self, key, edges):
        block = np.zeros((len(edges), self.mint_edge_dim), dtype=np.float32)
        if self.mint_edge_dim == 0:
            return block
        if self.mint_table is None or key not in self.mint_table:
            return block

        entry = self.mint_table[key]
        if "edge_feats" not in entry:
            return block

        source = np.asarray(entry["edge_feats"], dtype=np.float32)
        pairs = np.asarray(entry["edge_pairs"], dtype=np.int64)
        if len(pairs) == 0:
            return block

        packed = pairs[:, 0] * PAIR_STRIDE + pairs[:, 1]
        order = np.argsort(packed)
        packed = packed[order]
        source = source[order]

        wanted = edges[:, 0] * PAIR_STRIDE + edges[:, 1]
        slot = np.searchsorted(packed, wanted)
        slot = np.clip(slot, 0, len(packed) - 1)
        good = packed[slot] == wanted

        block[good] = source[slot[good]]
        return block

    def missing(self, receptor_names, peptide_names):
        count = 0
        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.node_table:
                count = count + 1
        return count

    # MINT rows for the residues this pair's nodes came from.
    #
    # The MINT cache stores only the contact residues, the same ones
    # the node cache stores, so the two are usually already in step.
    # They are still matched by residue number rather than by position,
    # because trusting two separate extraction runs to agree on
    # ordering is how silent misalignment gets into a result. A
    # residue the MINT cache does not have falls back to zeros.
    def mint_rows(self, key, ids, side):
        block = np.zeros((len(ids), self.mint_dim), dtype=np.float32)
        if self.mint_table is None:
            return block
        if key not in self.mint_table:
            return block

        entry = self.mint_table[key]
        source = np.asarray(entry[side], dtype=np.float32)
        source_ids = np.asarray(entry[side + "_ids"], dtype=np.int64)
        if len(source_ids) == 0:
            return block

        slot = np.searchsorted(source_ids, ids)
        slot = np.clip(slot, 0, len(source_ids) - 1)
        good = source_ids[slot] == ids

        block[good] = source[slot[good]]
        return block

    def build(self, receptor_names, peptide_names):
        node_blocks = []
        type_blocks = []
        graph_blocks = []
        source_blocks = []
        target_blocks = []
        edge_blocks = []

        offset = 0

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])

            width = self.feature_dim
            if self.mint_table is not None:
                width = width + self.mint_dim

            if key not in self.node_table:
                node_blocks.append(np.zeros((1, width), dtype=np.float32))
                type_blocks.append(np.zeros(1, dtype=np.int64))
                graph_blocks.append(np.full(1, position, dtype=np.int64))
                offset = offset + 1
                continue

            entry = self.node_table[key]
            rec_values = entry["rec_values"]
            pep_values = entry["pep_values"]
            rec_ids = entry["rec_ids"]
            pep_ids = entry["pep_ids"]

            node_count = len(rec_values) + len(pep_values)
            if node_count == 0:
                node_blocks.append(np.zeros((1, width), dtype=np.float32))
                type_blocks.append(np.zeros(1, dtype=np.int64))
                graph_blocks.append(np.full(1, position, dtype=np.int64))
                offset = offset + 1
                continue

            stacked = np.concatenate([rec_values, pep_values], axis=0)

            if self.mint_table is not None:
                rec_mint = self.mint_rows(key, rec_ids, "rec")
                pep_mint = self.mint_rows(key, pep_ids, "pep")
                extra = np.concatenate([rec_mint, pep_mint], axis=0)
                stacked = np.concatenate([stacked, extra], axis=1)

            kinds = np.zeros(node_count, dtype=np.int64)
            kinds[:len(rec_values)] = RECEPTOR_TYPE
            kinds[len(rec_values):] = PEPTIDE_TYPE

            node_blocks.append(stacked.astype(np.float32))
            type_blocks.append(kinds)
            graph_blocks.append(np.full(node_count, position, dtype=np.int64))

            if key in self.edge_table:
                bundle = self.edge_table[key]

                # src.pair_features stores a pair as the plain tuple
                # (features, edges). Dicts are accepted too so the
                # tests can build a table by hand without mirroring
                # that layout.
                if isinstance(bundle, dict):
                    raw_features = bundle["features"]
                    raw_edges = bundle["edges"]
                else:
                    raw_features = bundle[0]
                    raw_edges = bundle[1]

                features = np.asarray(raw_features, dtype=np.float32)
                edges = np.asarray(raw_edges, dtype=np.int64)

                r_slot = np.searchsorted(rec_ids, edges[:, 0])
                p_slot = np.searchsorted(pep_ids, edges[:, 1])

                # searchsorted returns an insertion point, which for a
                # residue that is not in the node list points at the
                # wrong node or past the end. Drop those rather than
                # wire an edge to whatever happens to sit there.
                good = np.ones(len(edges), dtype=bool)
                good = good & (r_slot < len(rec_ids))
                good = good & (p_slot < len(pep_ids))

                r_slot = np.clip(r_slot, 0, max(len(rec_ids) - 1, 0))
                p_slot = np.clip(p_slot, 0, max(len(pep_ids) - 1, 0))
                good = good & (rec_ids[r_slot] == edges[:, 0])
                good = good & (pep_ids[p_slot] == edges[:, 1])

                r_slot = r_slot[good]
                p_slot = p_slot[good]
                features = features[good]

                if self.mint_edge_dim > 0:
                    attention = self.mint_edge_rows(key, edges[good])
                    features = np.concatenate([features, attention],
                                              axis=1)

                left = offset + r_slot
                right = offset + len(rec_values) + p_slot

                # Both directions, so messages flow receptor to
                # peptide and back. The edge vector is the same either
                # way, because a contact is not directional.
                source_blocks.append(np.concatenate([left, right]))
                target_blocks.append(np.concatenate([right, left]))
                edge_blocks.append(np.concatenate([features, features],
                                                  axis=0))

            offset = offset + node_count

        nodes = np.concatenate(node_blocks, axis=0)
        node_types = np.concatenate(type_blocks, axis=0)
        graph_id = np.concatenate(graph_blocks, axis=0)

        if len(source_blocks) == 0:
            source = np.zeros(0, dtype=np.int64)
            target = np.zeros(0, dtype=np.int64)
            edge_values = np.zeros((0, self.edge_dim), dtype=np.float32)
        else:
            source = np.concatenate(source_blocks)
            target = np.concatenate(target_blocks)
            edge_values = np.concatenate(edge_blocks, axis=0)

        batch = {}
        batch["nodes"] = torch.as_tensor(nodes, device=self.device)
        batch["node_types"] = torch.as_tensor(node_types, device=self.device)
        batch["graph_id"] = torch.as_tensor(graph_id, device=self.device)
        batch["edge_values"] = torch.as_tensor(edge_values,
                                               device=self.device)

        stacked_index = np.stack([source, target], axis=0)
        batch["edge_index"] = torch.as_tensor(stacked_index,
                                              device=self.device)
        batch["count"] = len(receptor_names)
        return batch
