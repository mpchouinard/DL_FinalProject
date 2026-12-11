# Per residue node features at the contact positions, for the GNN.
#
#     python -m src.graph_nodes --contacts ~/deorphann/arpeggio
#
# Why this is separate from src.node_features. That cache pools each
# chain down to four 128 vectors per pair, which is all a pooled model
# needs. A graph network needs one node per residue, so it needs the
# rows kept apart.
#
# Keeping every residue would be about 4.8 GB. We only ever touch the
# residues that take part in a contact, which is roughly 20 on the
# receptor and 8 on the peptide, so keeping just those costs about
# 320 MB. Residues with no contact have no edges, so a message passing
# layer would never visit them anyway.
#
# Reads gpcr_T.h5 and pep_T.h5 out of the archives already in staging.
# Resumable per receptor, same as the other extractors.

import argparse
import os
import pickle
import time
import zipfile

import numpy as np

from src.arpeggio_graphs import load_contacts
from src.mint_pairs import pair_key, project_root
from src.pair_features import (dataset_name, download_archive,
                               fetch_file_index, FEATURE_DIM)


# Rows of a block at the given residue indices. Indices past the end of
# the block are dropped rather than trusted. Returns the kept indices
# alongside the rows, because the edge remapping needs to know which
# residue each node came from.
def take_rows(block, index):
    if len(index) == 0:
        empty_values = np.zeros((0, block.shape[1]), dtype=np.float32)
        return empty_values, np.zeros(0, dtype=np.int64)

    keep = index[index < block.shape[0]]
    if len(keep) == 0:
        empty_values = np.zeros((0, block.shape[1]), dtype=np.float32)
        return empty_values, np.zeros(0, dtype=np.int64)

    return block[keep, :].astype(np.float32), keep


# Reads one receptor's contact residue nodes for all of our peptides.
def gather_receptor(gpcr_path, pep_path, receptor_name, peptide_names,
                    contacts):
    import h5py

    rec_blocks = []
    rec_id_blocks = []
    rec_offsets = [0]

    pep_blocks = []
    pep_id_blocks = []
    pep_offsets = [0]

    kept_peptides = []
    missing = 0

    with h5py.File(gpcr_path, "r") as gpcr_handle:
        with h5py.File(pep_path, "r") as pep_handle:
            for peptide_name in peptide_names:
                key = pair_key(receptor_name, peptide_name)
                if key not in contacts:
                    missing = missing + 1
                    continue

                name = dataset_name(receptor_name, peptide_name)
                if name not in gpcr_handle or name not in pep_handle:
                    missing = missing + 1
                    continue

                receptor_block = gpcr_handle[name][:]
                peptide_block = pep_handle[name][:]

                r_side, p_side = contacts[key]
                r_index = np.unique(np.asarray(r_side, dtype=np.int64))
                p_index = np.unique(np.asarray(p_side, dtype=np.int64))

                rec_values, rec_ids = take_rows(receptor_block, r_index)
                pep_values, pep_ids = take_rows(peptide_block, p_index)

                rec_blocks.append(rec_values)
                rec_id_blocks.append(rec_ids)
                rec_offsets.append(rec_offsets[-1] + len(rec_values))

                pep_blocks.append(pep_values)
                pep_id_blocks.append(pep_ids)
                pep_offsets.append(pep_offsets[-1] + len(pep_values))

                kept_peptides.append(peptide_name)

    bundle = {}
    if len(rec_blocks) == 0:
        bundle["rec_values"] = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        bundle["rec_ids"] = np.zeros(0, dtype=np.int64)
        bundle["pep_values"] = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        bundle["pep_ids"] = np.zeros(0, dtype=np.int64)
    else:
        bundle["rec_values"] = np.concatenate(rec_blocks, axis=0)
        bundle["rec_ids"] = np.concatenate(rec_id_blocks, axis=0)
        bundle["pep_values"] = np.concatenate(pep_blocks, axis=0)
        bundle["pep_ids"] = np.concatenate(pep_id_blocks, axis=0)

    bundle["rec_offsets"] = np.array(rec_offsets, dtype=np.int64)
    bundle["pep_offsets"] = np.array(pep_offsets, dtype=np.int64)

    return bundle, kept_peptides, missing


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


# Reads the cache back as pair key -> dict of the four arrays a pair
# needs. rec_ids and pep_ids are the residue numbers each node came
# from, which is what lets the edge list be remapped onto the nodes.
def load_graph_nodes(output_path):
    import h5py

    table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]

            rec_values = group["rec_values"][:]
            rec_ids = group["rec_ids"][:]
            rec_offsets = group["rec_offsets"][:]
            pep_values = group["pep_values"][:]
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
                entry["rec_values"] = rec_values[r_start:r_stop]
                entry["rec_ids"] = rec_ids[r_start:r_stop]
                entry["pep_values"] = pep_values[p_start:p_stop]
                entry["pep_ids"] = pep_ids[p_start:p_stop]

                table[pair_key(receptor_name, peptide_name)] = entry

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    parser.add_argument("--out", default=None,
                        help="output cache, default embeddings/graph_nodes.h5")
    parser.add_argument("--staging", default=None,
                        help="scratch folder holding the archives")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many receptors, 0 means all")
    args = parser.parse_args()

    root = project_root()

    output_path = args.out
    if output_path is None:
        output_path = os.path.join(root, "embeddings", "graph_nodes.h5")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    staging = args.staging
    if staging is None:
        staging = os.path.join(os.path.expanduser("~"), "deorphann", "staging")
    os.makedirs(staging, exist_ok=True)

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

    contacts, total_edges, total_dropped = load_contacts(
        args.contacts, data["gpcr_seqs"], data["peptide_seqs"])
    print("contact pairs      : " + str(len(contacts)))

    index = fetch_file_index()
    done = finished_receptors(output_path)
    print("already finished   : " + str(len(done)))

    names = sorted(peptides_by_receptor.keys())
    started = time.time()
    processed = 0

    for receptor_name in names:
        if receptor_name in done:
            continue
        if receptor_name not in index:
            print("no archive for " + receptor_name)
            continue
        if args.limit > 0 and processed >= args.limit:
            break

        archive_path = os.path.join(
            staging, receptor_name + "_pair_representations.zip")
        download_archive(index[receptor_name], archive_path)

        peptide_names = sorted(peptides_by_receptor[receptor_name])

        with zipfile.ZipFile(archive_path) as archive:
            gpcr_member = receptor_name + "_gpcr_T.h5"
            pep_member = receptor_name + "_pep_T.h5"

            gpcr_path = archive.extract(gpcr_member, path=staging)
            pep_path = archive.extract(pep_member, path=staging)

        bundle, kept_peptides, missing = gather_receptor(
            gpcr_path, pep_path, receptor_name, peptide_names, contacts)

        write_receptor(output_path, receptor_name, bundle, kept_peptides)

        os.remove(gpcr_path)
        os.remove(pep_path)

        processed = processed + 1
        elapsed = (time.time() - started) / 60.0
        print("%-12s pairs %3d  rec nodes %6d  pep nodes %6d  missing %3d"
              "  (%.1f min)"
              % (receptor_name, len(kept_peptides),
                 len(bundle["rec_values"]), len(bundle["pep_values"]),
                 missing, elapsed), flush=True)

    print("")
    print("Done. Cache is " + output_path)


if __name__ == "__main__":
    main()
