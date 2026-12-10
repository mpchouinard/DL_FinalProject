# Loads DeorphaNN's Arpeggio contact maps and turns them into
# per pair receptor and peptide positions we can index with.
#
# Their parquet files hold one row per pair with two columns:
#     gpcr_peptide   "AEX-2-1_FLP-1-10"
#     contacts       list of [a, b] integer pairs
#
# Those integers are 1 based positions into the concatenated complex,
# receptor first and then peptide. So for a receptor of length lr:
#     receptor position (0 based) = index - 1          for index <= lr
#     peptide  position (0 based) = index - lr - 1     for index > lr
#
# Every edge has one endpoint on each chain. Edges show up in both
# directions, so we fold them into one undirected set.
#
# There are no contact types in these files, only which residue touches
# which. DeorphaNN's own chemistry features live in their 41 GB pair
# representation archive, not here. Say that in the writeup.
#
# Download and unpack first. The archive uses LZMA and the stock unzip
# on Turing is too old for it, so unpack with Python's zipfile module
# instead. See the README for the exact line.
#
# Check it with:
#     python -m src.arpeggio_graphs --contacts ~/deorphann/arpeggio

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from src.mint_pairs import pair_key, project_root


# Splits "AEX-2-1_FLP-1-10" into receptor and peptide.
# Both names contain hyphens, so split on the first underscore only.
def split_pair_name(name):
    parts = name.split("_", 1)
    return parts[0], parts[1]


# Turns one row's raw index pairs into receptor and peptide positions.
# Returns two arrays of equal length, one entry per undirected edge.
# Anything out of range is dropped and counted, because a silent bad
# index would poison the attention mask instead of failing loudly.
def convert_contacts(raw, receptor_length, peptide_length):
    seen = set()
    receptor_side = []
    peptide_side = []
    dropped = 0

    for entry in raw:
        a = int(entry[0])
        b = int(entry[1])

        # One endpoint per chain. Work out which is which.
        if a <= receptor_length and b > receptor_length:
            r_index = a - 1
            p_index = b - receptor_length - 1
        elif b <= receptor_length and a > receptor_length:
            r_index = b - 1
            p_index = a - receptor_length - 1
        else:
            dropped = dropped + 1
            continue

        if r_index < 0 or r_index >= receptor_length:
            dropped = dropped + 1
            continue
        if p_index < 0 or p_index >= peptide_length:
            dropped = dropped + 1
            continue

        key = (r_index, p_index)
        if key in seen:
            continue
        seen.add(key)
        receptor_side.append(r_index)
        peptide_side.append(p_index)

    return (np.array(receptor_side, dtype=np.int32),
            np.array(peptide_side, dtype=np.int32),
            dropped)


# Reads every parquet and builds one dict keyed the same way Nate's
# MINT cache is keyed, so the two line up without extra bookkeeping.
def load_contacts(folder, receptor_sequences, peptide_sequences):
    pattern = os.path.join(folder, "**", "*.parquet")
    files = sorted(glob.glob(pattern, recursive=True))

    if len(files) == 0:
        raise FileNotFoundError("no parquet files under " + folder)

    contacts = {}
    total_dropped = 0
    total_edges = 0

    for path in files:
        table = pd.read_parquet(path)
        names = table["gpcr_peptide"].to_numpy()
        raw_lists = table["contacts"].to_numpy()

        for row in range(len(table)):
            receptor_name, peptide_name = split_pair_name(str(names[row]))

            if receptor_name not in receptor_sequences:
                continue
            if peptide_name not in peptide_sequences:
                continue

            receptor_length = len(receptor_sequences[receptor_name])
            peptide_length = len(peptide_sequences[peptide_name])

            r_side, p_side, dropped = convert_contacts(
                raw_lists[row], receptor_length, peptide_length)

            total_dropped = total_dropped + dropped
            total_edges = total_edges + len(r_side)
            contacts[pair_key(receptor_name, peptide_name)] = (r_side, p_side)

    return contacts, total_edges, total_dropped


# Prints what we actually got so nobody has to trust this blind.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted parquet files")
    args = parser.parse_args()

    root = project_root()
    with open(os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb") as handle:
        data = pickle.load(handle)

    receptor_sequences = data["gpcr_seqs"]
    peptide_sequences = data["peptide_seqs"]
    pairs = data["pairs"]

    folder = os.path.expanduser(args.contacts)
    contacts, total_edges, total_dropped = load_contacts(
        folder, receptor_sequences, peptide_sequences)

    print("pairs with contacts : " + str(len(contacts)))
    print("edges total         : " + str(total_edges))
    print("edges dropped       : " + str(total_dropped))

    # How much of our real pair table is covered. Pairs with no contacts
    # are not an error. DeorphaNN drops peptides modeled outside the
    # pocket, and that absence is itself a signal worth keeping.
    receptors = pairs["GPCR name"].to_numpy()
    peptides = pairs["Peptide"].to_numpy()
    binds = pairs["binds"].to_numpy()

    covered = 0
    covered_agonists = 0
    agonists = 0
    empty = 0

    for row in range(len(pairs)):
        key = pair_key(receptors[row], peptides[row])
        is_agonist = bool(binds[row])
        if is_agonist:
            agonists = agonists + 1

        if key in contacts:
            covered = covered + 1
            if len(contacts[key][0]) == 0:
                empty = empty + 1
            if is_agonist:
                covered_agonists = covered_agonists + 1

    print("")
    print("our pairs           : " + str(len(pairs)))
    print("  covered           : " + str(covered)
          + "  (%.1f percent)" % (100.0 * covered / len(pairs)))
    print("  covered but empty : " + str(empty))
    print("our agonists        : " + str(agonists))
    print("  covered           : " + str(covered_agonists)
          + "  (%.1f percent)" % (100.0 * covered_agonists / max(agonists, 1)))

    sizes = []
    for key in contacts:
        sizes.append(len(contacts[key][0]))
    sizes = np.array(sizes)

    print("")
    print("edges per pair      : min %d  median %d  mean %.1f  max %d"
          % (sizes.min(), np.median(sizes), sizes.mean(), sizes.max()))

    if total_dropped > 0:
        print("")
        print("WARNING: " + str(total_dropped) + " contacts did not convert.")
        print("That means the index convention is not what we think it is.")
        print("Stop and check before building anything on top of this.")


if __name__ == "__main__":
    main()
