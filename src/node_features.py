# DeorphaNN's per residue node features, the other half of their input.
#
#     python -m src.node_features --contacts ~/deorphann/arpeggio
#
# The pair representation archives hold three members per receptor. The
# interaction file gave us per edge vectors, which got us to 0.3888 mAP
# against DeorphaNN's 0.45. The other two are node features:
#
#     <RECEPTOR>_gpcr_T.h5   one (L_r, 128) per pair
#     <RECEPTOR>_pep_T.h5    one (L_p, 128) per pair
#
# Keeping those whole would be about 4.8 GB, so this pools them instead.
# Four vectors per pair, 2 KB each, 45 MB for the lot:
#
#     receptor pooled over the Arpeggio contact positions
#     receptor pooled over the whole chain
#     peptide  pooled over the Arpeggio contact positions
#     peptide  pooled over the whole chain
#
# The interface pooled pair is the rough analogue of what DeorphaNN's
# GNN aggregates. The whole chain pair is there because it costs nothing
# and lets the model fall back on global context when the predicted
# interface is small or absent.
#
# Pairs with no contacts get a zero interface vector and a real whole
# chain vector, which matches how the edge cache treats them.
#
# Needs the archives in staging. They are already there if the
# extraction ran with --keep, which scripts/pair_features.sh does. This
# only decompresses about 60 MB per receptor rather than the 717 MB
# interaction file, so it is quick.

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

NODE_BLOCKS = 4


# Mean of the rows named by index. An empty index gives zeros, which is
# what an absent interface should look like.
def pooled(block, index):
    if len(index) == 0:
        return np.zeros(block.shape[1], dtype=np.float32)
    keep = index[index < block.shape[0]]
    if len(keep) == 0:
        return np.zeros(block.shape[1], dtype=np.float32)
    return block[keep, :].mean(axis=0).astype(np.float32)


# Reads one receptor's node features for every one of our peptides.
def gather_receptor(gpcr_path, pep_path, receptor_name, peptide_names, contacts):
    import h5py

    stacked = []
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

                receptor_interface = pooled(receptor_block, r_index)
                receptor_whole = receptor_block.mean(axis=0)
                receptor_whole = receptor_whole.astype(np.float32)

                peptide_interface = pooled(peptide_block, p_index)
                peptide_whole = peptide_block.mean(axis=0)
                peptide_whole = peptide_whole.astype(np.float32)

                rows = []
                rows.append(receptor_interface)
                rows.append(receptor_whole)
                rows.append(peptide_interface)
                rows.append(peptide_whole)

                block = np.stack(rows, axis=0)
                stacked.append(block)
                kept_peptides.append(peptide_name)

    if len(stacked) == 0:
        values = np.zeros((0, NODE_BLOCKS, FEATURE_DIM), dtype=np.float32)
    else:
        values = np.stack(stacked, axis=0).astype(np.float32)

    return values, kept_peptides, missing


def write_receptor(output_path, receptor_name, values, kept_peptides):
    import h5py

    with h5py.File(output_path, "a") as handle:
        if receptor_name in handle:
            del handle[receptor_name]

        group = handle.create_group(receptor_name)
        group.create_dataset("values", data=values,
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


# Reads the cache back as pair key -> (4, 128) array.
def load_node_features(output_path):
    import h5py

    table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]
            values = group["values"][:]
            peptides = group["peptides"][:]

            for position in range(len(peptides)):
                peptide_name = peptides[position]
                if isinstance(peptide_name, bytes):
                    peptide_name = peptide_name.decode("utf-8")
                table[pair_key(receptor_name, peptide_name)] = values[position]

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted Arpeggio parquet files")
    parser.add_argument("--out", default=None,
                        help="output cache, default embeddings/node_features.h5")
    parser.add_argument("--staging", default=None,
                        help="folder holding the archives, default ~/deorphann/staging")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many receptors, 0 means all")
    args = parser.parse_args()

    root = project_root()

    output_path = args.out
    if output_path is None:
        output_path = os.path.join(root, "embeddings", "node_features.h5")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    staging = args.staging
    if staging is None:
        staging = os.path.join(os.path.expanduser("~"), "deorphann", "staging")
    os.makedirs(staging, exist_ok=True)

    with open(os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb") as handle:
        data = pickle.load(handle)

    print("loading Arpeggio contacts")
    contacts, total_edges, total_dropped = load_contacts(
        os.path.expanduser(args.contacts), data["gpcr_seqs"], data["peptide_seqs"])

    if total_dropped > 0:
        raise ValueError("contacts did not convert cleanly, "
                         + str(total_dropped) + " dropped. Stop and check.")

    print("  pairs with contacts : " + str(len(contacts)))

    # Names come from the pair table. The sequence dicts each carry a
    # stray nan key from a blank row in the source CSVs.
    pairs = data["pairs"]
    receptor_column = pairs["GPCR name"].astype(str).to_numpy()
    peptide_column = pairs["Peptide"].astype(str).to_numpy()

    peptides_by_receptor = {}
    for row in range(len(pairs)):
        receptor_name = receptor_column[row]
        if receptor_name not in peptides_by_receptor:
            peptides_by_receptor[receptor_name] = set()
        peptides_by_receptor[receptor_name].add(peptide_column[row])

    print("")
    print("asking Zenodo for the file list")
    index = fetch_file_index()
    print("  pair representation archives : " + str(len(index)))

    wanted = []
    for receptor_name in sorted(peptides_by_receptor.keys()):
        if receptor_name in index:
            wanted.append(receptor_name)

    done = finished_receptors(output_path)
    if len(done) > 0:
        print("already cached : " + str(len(done)) + " receptors, skipping those")

    if args.limit > 0:
        remaining = []
        for receptor_name in wanted:
            if receptor_name not in done:
                remaining.append(receptor_name)
        wanted = remaining[:args.limit]

    print("")
    started = time.time()
    processed = 0

    for receptor_name in wanted:
        if receptor_name in done:
            continue

        entry = index[receptor_name]
        archive = os.path.join(staging, entry["key"])

        step = time.time()
        fetched = download_archive(entry, archive)

        gpcr_member = receptor_name + "_gpcr_T.h5"
        pep_member = receptor_name + "_pep_T.h5"

        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            for member in (gpcr_member, pep_member):
                if member not in names:
                    raise KeyError(member + " not in " + entry["key"])
                bundle.extract(member, staging)

        gpcr_path = os.path.join(staging, gpcr_member)
        pep_path = os.path.join(staging, pep_member)

        peptide_names = sorted(peptides_by_receptor[receptor_name])
        values, kept_peptides, missing = gather_receptor(
            gpcr_path, pep_path, receptor_name, peptide_names, contacts)

        write_receptor(output_path, receptor_name, values, kept_peptides)

        os.remove(gpcr_path)
        os.remove(pep_path)

        processed = processed + 1
        note = "cached"
        if fetched:
            note = "cached (archive was downloaded)"

        print("%-14s %5d pairs  %5.1f MB  %5.1f s  %s"
              % (receptor_name, len(kept_peptides), values.nbytes / 1e6,
                 time.time() - step, note), flush=True)

        if missing > 0:
            print("               %d pairs had no contacts entry or no dataset"
                  % missing)

    print("")
    print("receptors this run : " + str(processed))
    print("wall clock         : %.1f min" % ((time.time() - started) / 60.0))
    print("cache              : " + output_path)

    if os.path.exists(output_path):
        print("cache size         : %.1f MB"
              % (os.path.getsize(output_path) / 1e6))


if __name__ == "__main__":
    main()
