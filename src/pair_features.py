# Pulls DeorphaNN's per edge interaction features out of their Zenodo
# pair representation archive and caches only the parts we use.
#
#     python -m src.pair_features --contacts ~/deorphann/arpeggio
#
# Why this exists. Six experiments in a row came back null: embedding
# size, model capacity, per fold tuning, the loss, interaction aware
# pretraining with MINT, and interface topology from the Arpeggio
# contact masks. The one input DeorphaNN has that we never had is the
# AlphaFold pair representation, one learned vector per receptor by
# peptide residue position. This caches those vectors at the contact
# positions so we can test whether that is where their margin lives.
#
# Archive layout, confirmed by inspection and not by guessing:
#
#   <RECEPTOR>_pair_representations.zip holds three LZMA members
#     <RECEPTOR>_gpcr_T.h5          one (L_r, 128) per pair
#     <RECEPTOR>_pep_T.h5           one (L_p, 128) per pair
#     <RECEPTOR>_interaction.h5     one (L_p, L_r, 128) per pair
#
#   Every member keys its datasets by
#     "<RECEPTOR>_<PEPTIDE>_pair_repr_average_of_5_models.npy"
#
#   Row counts match our FASTA lengths exactly, so the 0 based indices
#   that src.arpeggio_graphs already returns address these arrays with
#   no alignment layer in between. That was checked on AEX-2-1 for the
#   receptor and for seven peptides before any of this was written.
#
#   Note the axis order. Peptide comes first in interaction.h5, so the
#   feature for contact (r_index, p_index) is dset[p_index, r_index].
#
# We only keep the ~30 contact edges per pair, which turns 41 GB of
# archive into roughly 340 MB of cache. Nothing is written into the
# repo: the output is an .h5 file, already gitignored.
#
# The whole archive is never held at once. Per receptor we download,
# extract, read the contact rows, then delete. Peak disk is about
# 1.2 GB. The run is resumable, so a job that dies partway through
# picks up at the next receptor.

import argparse
import hashlib
import json
import os
import pickle
import shutil
import time
import urllib.request
import zipfile

import numpy as np

from src.arpeggio_graphs import load_contacts
from src.mint_pairs import pair_key, project_root


RECORD_ID = "20862123"
RECORD_URL = "https://zenodo.org/api/records/" + RECORD_ID
FEATURE_DIM = 128

# Generic. Zenodo asks automated clients to identify themselves and
# that identity is not the user's business to hand over.
USER_AGENT = "deorphann-feature-extractor/1.0"


def dataset_name(receptor_name, peptide_name):
    return receptor_name + "_" + peptide_name + "_pair_repr_average_of_5_models.npy"


# Asks Zenodo what is actually in the record instead of assuming 65
# file names. Returns receptor name -> file entry.
def fetch_file_index():
    request = urllib.request.Request(RECORD_URL,
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        record = json.loads(response.read().decode("utf-8"))

    suffix = "_pair_representations.zip"
    index = {}
    for entry in record.get("files", []):
        key = entry.get("key", "")
        if key.endswith(suffix):
            receptor_name = key[:-len(suffix)]
            index[receptor_name] = entry

    return index


# Streams one archive to disk and checks it against what Zenodo said
# it should be. A short or corrupt download would otherwise show up
# much later as a confusing HDF5 error.
def download_archive(entry, destination):
    expected_size = entry.get("size")
    checksum = entry.get("checksum", "")

    if os.path.exists(destination):
        if expected_size is None or os.path.getsize(destination) == expected_size:
            return False

    url = RECORD_URL + "/files/" + entry["key"] + "/content"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    # Write to a scratch name and rename only once the file is whole.
    # A reader in another process then never sees a partial archive,
    # which is what lets a download helper and the extraction job share
    # one staging folder safely.
    partial = destination + ".part"

    digest = hashlib.md5()
    with urllib.request.urlopen(request, timeout=300) as response:
        with open(partial, "wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if len(chunk) == 0:
                    break
                handle.write(chunk)
                digest.update(chunk)

    actual_size = os.path.getsize(partial)
    if expected_size is not None and actual_size != expected_size:
        os.remove(partial)
        raise IOError("size mismatch for " + entry["key"]
                      + ": got " + str(actual_size)
                      + " expected " + str(expected_size))

    if checksum.startswith("md5:"):
        if digest.hexdigest() != checksum[4:]:
            os.remove(partial)
            raise IOError("checksum mismatch for " + entry["key"])

    os.replace(partial, destination)
    return True


# Reads the contact feature vectors for every one of our peptides on
# one receptor. Returns stacked features, stacked edges, the peptide
# order and the offsets that cut the stack back into pairs.
def gather_receptor(interaction_path, receptor_name, peptide_names, contacts):
    import h5py

    features = []
    edges = []
    kept_peptides = []
    offsets = [0]
    missing = 0
    running = 0

    with h5py.File(interaction_path, "r") as handle:
        for peptide_name in peptide_names:
            key = pair_key(receptor_name, peptide_name)
            if key not in contacts:
                missing = missing + 1
                continue

            r_side, p_side = contacts[key]
            kept_peptides.append(peptide_name)

            if len(r_side) == 0:
                offsets.append(running)
                continue

            name = dataset_name(receptor_name, peptide_name)
            if name not in handle:
                missing = missing + 1
                kept_peptides.pop()
                continue

            dset = handle[name]

            # Read only the peptide rows we need. Peptide is the first
            # axis, so this is a few MB rather than the whole block.
            unique_p = np.unique(p_side)
            block = dset[unique_p, :, :]

            lookup = {}
            for position in range(len(unique_p)):
                lookup[int(unique_p[position])] = position

            rows = np.empty(len(p_side), dtype=np.int64)
            for position in range(len(p_side)):
                rows[position] = lookup[int(p_side[position])]

            picked = block[rows, r_side.astype(np.int64), :]

            features.append(np.asarray(picked, dtype=np.float32))
            stacked_edges = np.stack([r_side, p_side], axis=1)
            edges.append(stacked_edges.astype(np.int32))

            running = running + len(r_side)
            offsets.append(running)

    if len(features) == 0:
        feature_array = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        edge_array = np.zeros((0, 2), dtype=np.int32)
    else:
        feature_array = np.concatenate(features, axis=0)
        edge_array = np.concatenate(edges, axis=0)

    return (feature_array, edge_array, kept_peptides,
            np.array(offsets, dtype=np.int64), missing)


# Writes one receptor's block. Stacking per receptor keeps the file at
# a couple of hundred objects instead of forty thousand.
def write_receptor(output_path, receptor_name, feature_array, edge_array,
                   kept_peptides, offsets):
    import h5py

    with h5py.File(output_path, "a") as handle:
        if receptor_name in handle:
            del handle[receptor_name]

        group = handle.create_group(receptor_name)
        group.create_dataset("features", data=feature_array,
                             compression="gzip", compression_opts=4)
        group.create_dataset("edges", data=edge_array,
                             compression="gzip", compression_opts=4)
        group.create_dataset("offsets", data=offsets)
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


# Reads the cache back into the same shape the training code wants:
# pair key -> (features, edges). Features are (n_edges, 128).
def load_pair_features(output_path):
    import h5py

    table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]
            features = group["features"][:]
            edges = group["edges"][:]
            offsets = group["offsets"][:]
            peptides = group["peptides"][:]

            for position in range(len(peptides)):
                peptide_name = peptides[position]
                if isinstance(peptide_name, bytes):
                    peptide_name = peptide_name.decode("utf-8")

                start = int(offsets[position])
                stop = int(offsets[position + 1])
                key = pair_key(receptor_name, peptide_name)
                table[key] = (features[start:stop], edges[start:stop])

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", default=None,
                        help="folder holding the extracted Arpeggio parquet files")
    parser.add_argument("--out", default=None,
                        help="output cache, default embeddings/pair_features.h5")
    parser.add_argument("--staging", default=None,
                        help="scratch folder for downloads, default ~/deorphann/staging")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many receptors, 0 means all")
    parser.add_argument("--keep", action="store_true",
                        help="keep the downloaded archives instead of deleting them")
    parser.add_argument("--download-only", action="store_true",
                        help="fetch the archives into staging and extract nothing")
    args = parser.parse_args()

    root = project_root()

    output_path = args.out
    if output_path is None:
        output_path = os.path.join(root, "embeddings", "pair_features.h5")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    staging = args.staging
    if staging is None:
        staging = os.path.join(os.path.expanduser("~"), "deorphann", "staging")
    os.makedirs(staging, exist_ok=True)

    # Fetching and extracting are separable, and on Turing they want to
    # run in different places. The login node pulls from Zenodo an order
    # of magnitude faster than a compute node does, while the extraction
    # is decompression bound and belongs in a batch job. Downloads land
    # atomically, so this can run at the same time as the extraction and
    # the job will simply find the archives already waiting.
    if args.download_only:
        print("asking Zenodo for the file list")
        index = fetch_file_index()
        print("  pair representation archives : " + str(len(index)))
        print("")

        names = sorted(index.keys())
        fetched = 0
        skipped = 0
        total_bytes = 0
        clock = time.time()

        for receptor_name in names:
            entry = index[receptor_name]
            destination = os.path.join(staging, entry["key"])

            step = time.time()
            if download_archive(entry, destination):
                size = os.path.getsize(destination)
                fetched = fetched + 1
                total_bytes = total_bytes + size
                elapsed = max(time.time() - step, 0.001)
                print("%-14s %7.1f MB  %5.1f s  %5.1f MB/s"
                      % (receptor_name, size / 1e6, elapsed,
                         size / 1e6 / elapsed), flush=True)
            else:
                skipped = skipped + 1
                print("%-14s already in staging" % receptor_name, flush=True)

        total = max(time.time() - clock, 0.001)
        print("")
        print("fetched            : " + str(fetched))
        print("already present    : " + str(skipped))
        print("downloaded         : %.1f GB" % (total_bytes / 1e9))
        print("wall clock         : %.1f min" % (total / 60.0))
        if total_bytes > 0:
            print("average rate       : %.1f MB/s" % (total_bytes / 1e6 / total))
        return

    if args.contacts is None:
        raise ValueError("--contacts is required unless --download-only is set")

    with open(os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb") as handle:
        data = pickle.load(handle)

    receptor_sequences = data["gpcr_seqs"]
    peptide_sequences = data["peptide_seqs"]

    print("loading Arpeggio contacts")
    contacts, total_edges, total_dropped = load_contacts(
        os.path.expanduser(args.contacts), receptor_sequences, peptide_sequences)

    if total_dropped > 0:
        raise ValueError("contacts did not convert cleanly, "
                         + str(total_dropped) + " dropped. Stop and check.")

    print("  pairs with contacts : " + str(len(contacts)))
    print("  edges total         : " + str(total_edges))

    # Names come from the pair table, never from the sequence dicts.
    # Those dicts carry one stray nan key each, left over from a blank
    # row in the source CSVs, which makes sorting their keys compare a
    # float against a string. The pair table is the authoritative list
    # of what we score anyway: 65 receptors by 339 peptides.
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

    wanted = sorted(peptides_by_receptor.keys())
    absent = []
    for receptor_name in wanted:
        if receptor_name not in index:
            absent.append(receptor_name)

    if len(absent) > 0:
        print("")
        print("WARNING: no archive on Zenodo for " + str(len(absent))
              + " of our receptors:")
        for receptor_name in absent:
            print("  " + receptor_name)
        print("Those pairs get no features. Note it in the writeup.")

    todo = []
    for receptor_name in wanted:
        if receptor_name in index:
            todo.append(receptor_name)

    done = finished_receptors(output_path)
    if len(done) > 0:
        print("")
        print("already cached : " + str(len(done)) + " receptors, skipping those")

    if args.limit > 0:
        remaining = []
        for receptor_name in todo:
            if receptor_name not in done:
                remaining.append(receptor_name)
        todo = remaining[:args.limit]

    print("")
    started = time.time()
    processed = 0

    for receptor_name in todo:
        if receptor_name in done:
            continue

        entry = index[receptor_name]
        archive = os.path.join(staging, entry["key"])
        member = receptor_name + "_interaction.h5"
        extracted = os.path.join(staging, member)

        step = time.time()
        downloaded = download_archive(entry, archive)

        with zipfile.ZipFile(archive) as bundle:
            if member not in bundle.namelist():
                raise KeyError(member + " not in " + entry["key"])
            bundle.extract(member, staging)

        peptide_names = sorted(peptides_by_receptor[receptor_name])
        result = gather_receptor(extracted, receptor_name,
                                peptide_names, contacts)
        feature_array, edge_array, kept_peptides, offsets, missing = result

        write_receptor(output_path, receptor_name, feature_array,
                       edge_array, kept_peptides, offsets)

        os.remove(extracted)
        if not args.keep:
            os.remove(archive)

        processed = processed + 1
        elapsed = time.time() - step
        note = "cached"
        if not downloaded:
            note = "cached (archive was already here)"

        print("%-14s %5d pairs  %7d edges  %5.1f MB  %5.1f s  %s"
              % (receptor_name, len(kept_peptides), len(feature_array),
                 feature_array.nbytes / 1e6, elapsed, note), flush=True)

        if missing > 0:
            print("               %d pairs had no contacts entry or no dataset"
                  % missing)

    total = time.time() - started
    print("")
    print("receptors this run : " + str(processed))
    print("wall clock         : %.1f min" % (total / 60.0))
    print("cache              : " + output_path)

    if os.path.exists(output_path):
        print("cache size         : %.1f MB"
              % (os.path.getsize(output_path) / 1e6))

    leftover = shutil.disk_usage(staging)
    print("staging free       : %.1f GB" % (leftover.free / 1e9))


if __name__ == "__main__":
    main()
