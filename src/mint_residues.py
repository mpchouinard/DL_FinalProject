# Per residue MINT vectors at the contact positions.
#
#     python -m src.mint_residues --contacts ~/deorphann/arpeggio
#
# Why this exists. src.embed_mint already runs MINT, but it keeps the
# mean over each chain, one 1280 vector per chain per pair. That is
# what MINTWrapper returns, and averaging a whole receptor into one
# vector throws away exactly the thing MINT is good at. Its selling
# point is cross chain attention, so the residue sitting in the
# binding pocket is the residue whose vector carries the interaction.
#
# The earlier MINT arm scored 0.0958 against ESM-2's 0.0919, which is
# a tie. That arm used the pooled vectors. This one keeps the residues,
# so the graph network can put a MINT vector on every interface node.
# Whether that changes the answer is the open question.
#
# How the residues are recovered. MINTWrapper.forward pools
# representations[33], so this calls the inner model and takes that
# tensor before any pooling. CollateFn lays a batch out as
#
#     <cls> receptor residues <eos> pad | <cls> peptide residues <eos> pad
#
# with chain_ids 0 on the left block and 1 on the right. So receptor
# residue i sits at column 1 + i, and peptide residue j sits at
# column (width of the receptor block) + 1 + j.
#
# Only contact residues are kept, about 28 a pair, which holds the
# output near 1.6 GB in float16 instead of 23 GB for whole chains.

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.arpeggio_graphs import load_contacts
from src.embed_mint import import_mint, pick_device, resolve_mint_paths
from src.mint_pairs import pair_key, project_root

REPR_LAYER = 33
MINT_DIM = 1280
REPORT_EVERY = 1000


# Residue columns for one pair inside a collated batch.
#
# receptor_width is how many columns the receptor block takes, which
# is the longest receptor in the batch plus its cls and eos. The
# peptide block starts straight after it.
def residue_columns(receptor_width, r_ids, p_ids):
    rec_columns = 1 + r_ids
    pep_columns = receptor_width + 1 + p_ids
    return rec_columns, pep_columns


def write_receptor(output_path, receptor_name, bundle, kept_peptides):
    import h5py

    with h5py.File(output_path, "a") as handle:
        if receptor_name in handle:
            del handle[receptor_name]

        group = handle.create_group(receptor_name)
        for name in bundle:
            group.create_dataset(name, data=bundle[name],
                                 compression="gzip", compression_opts=4)
        group.create_dataset("peptides",
                             data=np.array(kept_peptides, dtype=object),
                             dtype=h5py.string_dtype())
        group.attrs["complete"] = True


def finished_receptors(output_path):
    import h5py

    if not os.path.exists(output_path):
        return set()

    done = set()
    with h5py.File(output_path, "r") as handle:
        for name in handle:
            if handle[name].attrs.get("complete", False):
                done.add(name)
    return done


# Pair key -> the MINT rows and the residue numbers they belong to.
def load_mint_residues(output_path):
    import h5py

    table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]

            rec_values = group["rec"][:]
            rec_ids = group["rec_ids"][:]
            rec_offsets = group["rec_offsets"][:]
            pep_values = group["pep"][:]
            pep_ids = group["pep_ids"][:]
            pep_offsets = group["pep_offsets"][:]
            peptides = group["peptides"][:]

            for position in range(len(peptides)):
                peptide_name = peptides[position]
                if isinstance(peptide_name, bytes):
                    peptide_name = peptide_name.decode("utf-8")

                r_start = rec_offsets[position]
                r_stop = rec_offsets[position + 1]
                p_start = pep_offsets[position]
                p_stop = pep_offsets[position + 1]

                entry = {}
                entry["rec"] = rec_values[r_start:r_stop].astype(np.float32)
                entry["rec_ids"] = rec_ids[r_start:r_stop]
                entry["pep"] = pep_values[p_start:p_stop].astype(np.float32)
                entry["pep_ids"] = pep_ids[p_start:p_stop]

                table[pair_key(receptor_name, peptide_name)] = entry

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    parser.add_argument("--out", default=None,
                        help="output cache, default embeddings/mint_residues.h5")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="pairs per forward pass, drop it if CUDA runs out")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many receptors, 0 means all")
    args = parser.parse_args()

    root = project_root()

    output_path = args.out
    if output_path is None:
        output_path = os.path.join(root, "embeddings", "mint_residues.h5")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(os.path.join(root, "Data",
                           "c_elegans_preprocessed.pkl"), "rb") as handle:
        data = pickle.load(handle)

    pairs = data["pairs"]
    receptor_column = pairs["GPCR name"].astype(str).to_numpy()
    peptide_column = pairs["Peptide"].astype(str).to_numpy()

    peptides_by_receptor = {}
    for row in range(len(pairs)):
        receptor_name = receptor_column[row]
        if receptor_name not in peptides_by_receptor:
            peptides_by_receptor[receptor_name] = set()
        peptides_by_receptor[receptor_name].add(peptide_column[row])

    gpcr_seqs = data["gpcr_seqs"]
    peptide_seqs = data["peptide_seqs"]

    contacts, total_edges, total_dropped = load_contacts(
        args.contacts, gpcr_seqs, peptide_seqs)
    print("contact pairs      : " + str(len(contacts)))

    mint_root, checkpoint, config_path = resolve_mint_paths(Path(root))
    if not mint_root.is_dir():
        print("MINT repo not found at " + str(mint_root))
        sys.exit(1)
    if not checkpoint.is_file():
        print("MINT checkpoint not found at " + str(checkpoint))
        sys.exit(1)

    CollateFn, MINTWrapper, load_config = import_mint(mint_root)
    cfg = load_config(str(config_path))
    device = pick_device()
    print("device             : " + device)

    wrapper = MINTWrapper(cfg, str(checkpoint), sep_chains=True,
                          device=device, use_multimer=True)
    wrapper.eval()

    collate = CollateFn(truncation_seq_length=None)

    done = finished_receptors(output_path)
    print("already finished   : " + str(len(done)))

    names = sorted(peptides_by_receptor.keys())
    started = time.time()
    processed = 0
    written = 0

    for receptor_name in names:
        if receptor_name in done:
            continue
        if args.limit > 0 and processed >= args.limit:
            break

        receptor_sequence = gpcr_seqs[receptor_name]
        peptide_names = sorted(peptides_by_receptor[receptor_name])

        rec_blocks = []
        rec_id_blocks = []
        rec_offsets = [0]
        pep_blocks = []
        pep_id_blocks = []
        pep_offsets = [0]
        kept_peptides = []

        batch_names = []
        for peptide_name in peptide_names:
            key = pair_key(receptor_name, peptide_name)
            if key not in contacts:
                continue
            batch_names.append(peptide_name)

        for start in range(0, len(batch_names), args.batch_size):
            chunk = batch_names[start:start + args.batch_size]

            rows = []
            for peptide_name in chunk:
                rows.append((receptor_sequence, peptide_seqs[peptide_name]))

            chains, chain_ids = collate(rows)
            chains = chains.to(device)
            chain_ids = chain_ids.to(device)

            with torch.no_grad():
                out = wrapper.model(chains, chain_ids,
                                    repr_layers=[REPR_LAYER])
                hidden = out["representations"][REPR_LAYER].float().cpu()

            # Where the peptide block starts. chain_ids is 0 across
            # the receptor block and 1 across the peptide block, so
            # the first 1 marks the boundary.
            flags = chain_ids[0].cpu().numpy()
            receptor_width = int(np.argmax(flags == 1))

            for position in range(len(chunk)):
                peptide_name = chunk[position]
                key = pair_key(receptor_name, peptide_name)

                r_side, p_side = contacts[key]
                r_ids = np.unique(np.asarray(r_side, dtype=np.int64))
                p_ids = np.unique(np.asarray(p_side, dtype=np.int64))

                rec_columns, pep_columns = residue_columns(
                    receptor_width, r_ids, p_ids)

                width = hidden.shape[1]
                rec_good = rec_columns < width
                pep_good = pep_columns < width

                rec_rows = hidden[position, rec_columns[rec_good], :]
                pep_rows = hidden[position, pep_columns[pep_good], :]

                rec_blocks.append(rec_rows.numpy().astype(np.float16))
                rec_id_blocks.append(r_ids[rec_good])
                rec_offsets.append(rec_offsets[-1] + int(rec_good.sum()))

                pep_blocks.append(pep_rows.numpy().astype(np.float16))
                pep_id_blocks.append(p_ids[pep_good])
                pep_offsets.append(pep_offsets[-1] + int(pep_good.sum()))

                kept_peptides.append(peptide_name)

        bundle = {}
        if len(rec_blocks) == 0:
            bundle["rec"] = np.zeros((0, MINT_DIM), dtype=np.float16)
            bundle["rec_ids"] = np.zeros(0, dtype=np.int64)
            bundle["pep"] = np.zeros((0, MINT_DIM), dtype=np.float16)
            bundle["pep_ids"] = np.zeros(0, dtype=np.int64)
        else:
            bundle["rec"] = np.concatenate(rec_blocks, axis=0)
            bundle["rec_ids"] = np.concatenate(rec_id_blocks, axis=0)
            bundle["pep"] = np.concatenate(pep_blocks, axis=0)
            bundle["pep_ids"] = np.concatenate(pep_id_blocks, axis=0)

        bundle["rec_offsets"] = np.array(rec_offsets, dtype=np.int64)
        bundle["pep_offsets"] = np.array(pep_offsets, dtype=np.int64)

        write_receptor(output_path, receptor_name, bundle, kept_peptides)

        processed = processed + 1
        written = written + len(kept_peptides)
        elapsed = (time.time() - started) / 60.0
        print("%-12s pairs %3d  rec rows %6d  pep rows %6d  (%.1f min)"
              % (receptor_name, len(kept_peptides),
                 len(bundle["rec"]), len(bundle["pep"]), elapsed), flush=True)

    print("")
    print("pairs written      : " + str(written))
    print("Done. Cache is " + output_path)


if __name__ == "__main__":
    main()


# Adapter for Nate's cache, embeddings/mint_graph_features.h5.
#
# Nate's src.mint_graph_features extracts the same MINT hidden states
# this module does, and also the cross chain attention for edges. Once
# his cache exists there is no reason to run MINT twice, so the graph
# arms read his file through here instead.
#
# His layout against ours:
#
#   gpcr_feats    contact receptor residues      -> rec
#   gpcr_indices  their residue numbers          -> rec_ids
#   pep_feats     every peptide residue in order -> pep
#   (no indices, the order is the residue number) -> pep_ids
#
# His 660-d cross chain attention comes through as edge_feats and
# edge_pairs, which the gnnall arm concatenates onto the AlphaFold
# edge vectors. That arm is the full combination: both sources on
# both the nodes and the edges.
def load_mint_graph_adapter(output_path):
    from src.mint_graph_features import load_mint_graph_features

    source = load_mint_graph_features(output_path)

    table = {}
    for key in source:
        entry = source[key]

        rec_values = np.asarray(entry["gpcr_feats"], dtype=np.float32)
        rec_ids = np.asarray(entry["gpcr_indices"], dtype=np.int64)
        pep_values = np.asarray(entry["pep_feats"], dtype=np.float32)
        pep_ids = np.arange(len(pep_values), dtype=np.int64)

        # mint_rows matches by residue number with searchsorted, so the
        # ids have to be sorted. His receptor indices come from
        # np.unique and already are, but a cache built another way
        # would break the lookup silently rather than loudly.
        order = np.argsort(rec_ids)
        rec_ids = rec_ids[order]
        rec_values = rec_values[order]

        converted = {}
        converted["rec"] = rec_values
        converted["rec_ids"] = rec_ids
        converted["pep"] = pep_values
        converted["pep_ids"] = pep_ids
        converted["edge_feats"] = np.asarray(entry["edge_feats"],
                                             dtype=np.float32)
        converted["edge_pairs"] = np.asarray(entry["edge_pairs"],
                                             dtype=np.int64)

        table[key] = converted

    return table


# Reads whichever MINT cache the path actually holds.
def load_any_mint_cache(output_path):
    import h5py

    with h5py.File(output_path, "r") as handle:
        names = list(handle)
        if len(names) == 0:
            return {}
        probe = handle[names[0]]
        theirs = "gpcr_node_features" in probe

    if theirs:
        print("MINT cache     : mint_graph_features layout")
        return load_mint_graph_adapter(output_path)

    print("MINT cache     : mint_residues layout")
    return load_mint_residues(output_path)
