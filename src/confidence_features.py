# Pulls AlphaFold's own confidence out of DeorphaNN's relaxed PDB
# archive and reduces each complex to six numbers.
#
#     python -m src.confidence_features --contacts ~/deorphann/arpeggio
#
# Why this exists. The edge feature arm reaches 0.389 mAP from the
# 128 dimensional pair representation at the contact positions, and
# two controls say that is real. Neither control asks the cheapest
# question there is. AlphaFold already emits a per residue confidence,
# pLDDT, and a model that is confident about a complex is a model
# that thinks the complex is plausible. If six scalars of confidence
# score anywhere near 0.389, then the 128 dimensional story collapses
# into "AlphaFold is sure about real binders" and the claim has to be
# written much more narrowly.
#
# This is the control that should have run alongside edgecount and
# shuffled. It did not, so it runs now.
#
# Where the numbers come from. AlphaFold writes pLDDT into the PDB
# B factor column, one value repeated across every atom of a residue.
# Taking the CA atom of each residue gives one value per residue.
# Checked by hand on AEX-2-1 with FLP-1-1, where chain A holds 321
# residues, which is the receptor FASTA length exactly, and chain B
# holds 9, which is the peptide length. So the 0 based contact
# indices from src.arpeggio_graphs address these arrays directly,
# the same way they address the pair representation.
#
# The archive is 1.6 GB and holds one relaxed PDB per complex, the
# single highest peptide pLDDT model of the five. Members are read
# straight out of the zip, so nothing is unpacked to disk.

import argparse
import os
import pickle
import time
import zipfile

import numpy as np

from src.arpeggio_graphs import load_contacts
from src.mint_pairs import pair_key, project_root
from src.pair_features import RECORD_URL, USER_AGENT, download_archive

import json
import urllib.request


ARCHIVE_KEY = "DeorphaNN_training_relaxed-PDBs.zip"

# receptor whole chain, peptide whole chain, receptor at the
# interface, peptide at the interface, peptide floor, peptide ceiling.
CONFIDENCE_DIM = 6
COLUMNS = ("rec_mean", "pep_mean", "rec_iface", "pep_iface",
           "pep_min", "pep_max")

# AlphaFold reports pLDDT on a 0 to 100 scale. Dividing by this keeps
# the features in the same rough range as everything else the model
# sees, which matters because there is no LayerNorm on this branch.
PLDDT_SCALE = 100.0

RECEPTOR_CHAIN = "A"
PEPTIDE_CHAIN = "B"

REPORT_EVERY = 2000


# Zenodo entry for one named file in the record.
def fetch_entry(key):
    request = urllib.request.Request(RECORD_URL,
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        record = json.loads(response.read().decode("utf-8"))

    for entry in record.get("files", []):
        if entry.get("key", "") == key:
            return entry

    raise KeyError("record " + RECORD_URL + " has no file named " + key)


# One pLDDT value per residue, split by chain. Reads the CA atom of
# each residue, because every atom of a residue carries the same
# pLDDT and the CA is always present.
def read_plddt(handle):
    receptor = []
    peptide = []

    for raw in handle:
        if not raw.startswith(b"ATOM"):
            continue

        line = raw.decode("ascii", "ignore")
        if line[12:16] != " CA ":
            continue

        chain = line[21]
        if chain != RECEPTOR_CHAIN and chain != PEPTIDE_CHAIN:
            continue

        text = line[60:66].strip()
        if len(text) == 0:
            continue

        value = float(text)
        if chain == RECEPTOR_CHAIN:
            receptor.append(value)
        else:
            peptide.append(value)

    return np.array(receptor, dtype=np.float32), np.array(peptide, dtype=np.float32)


# Mean over the residues an index picks out. Out of range indices are
# dropped rather than trusted, and an empty selection falls back to
# the whole chain so the feature is never a silent zero.
def interface_mean(values, index):
    if len(values) == 0:
        return 0.0

    keep = index[index < len(values)]
    if len(keep) == 0:
        return float(values.mean())

    return float(values[keep].mean())


# Splits a member name back into the receptor and peptide it belongs
# to. Names look like
#   amber_r_AEX-2-1_FLP-1-1_unrelaxed_rank_003_..._seed_000.pdb
# Neither receptor nor peptide names contain an underscore, which was
# checked against the pair table, so one split is enough. The result
# is still looked up in the known pair set before it is trusted.
def split_member(name, known_pairs):
    base = os.path.basename(name)
    if not base.endswith(".pdb"):
        return None

    marker = "_unrelaxed_"
    position = base.find(marker)
    if position < 0:
        return None

    head = base[:position]

    prefix = "amber_r_"
    if head.startswith(prefix):
        head = head[len(prefix):]

    parts = head.split("_")
    if len(parts) != 2:
        return None

    candidate = (parts[0], parts[1])
    if candidate not in known_pairs:
        return None

    return candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", required=True,
                        help="folder holding the extracted Arpeggio parquet files")
    parser.add_argument("--out", default=None,
                        help="output csv, default embeddings/confidence_features.csv")
    parser.add_argument("--staging", default=None,
                        help="scratch folder for the download, default ~/deorphann/staging")
    parser.add_argument("--keep", action="store_true",
                        help="keep the archive instead of deleting it")
    args = parser.parse_args()

    root = project_root()

    output_path = args.out
    if output_path is None:
        output_path = os.path.join(root, "embeddings",
                                   "confidence_features.csv")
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

    known_pairs = set()
    for row in range(len(pairs)):
        known_pairs.add((receptor_column[row], peptide_column[row]))

    print("pairs in the table : " + str(len(known_pairs)))

    contacts, total_edges, total_dropped = load_contacts(
        args.contacts, data["gpcr_seqs"], data["peptide_seqs"])
    print("contact pairs      : " + str(len(contacts)))
    print("contact edges      : " + str(total_edges))

    entry = fetch_entry(ARCHIVE_KEY)
    archive_path = os.path.join(staging, ARCHIVE_KEY)

    size_mb = entry.get("size", 0) / 1e6
    print("archive            : " + ARCHIVE_KEY
          + " (" + ("%.0f" % size_mb) + " MB)")

    started = time.time()
    fetched = download_archive(entry, archive_path)
    if fetched:
        print("downloaded in      : "
              + ("%.1f" % ((time.time() - started) / 60.0)) + " min")
    else:
        print("already in staging")

    rows = []
    seen = set()
    no_contacts = 0
    unmatched = 0

    started = time.time()
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        print("members            : " + str(len(names)))

        for position in range(len(names)):
            name = names[position]

            found = split_member(name, known_pairs)
            if found is None:
                if name.endswith(".pdb"):
                    unmatched = unmatched + 1
                continue

            receptor_name = found[0]
            peptide_name = found[1]
            key = pair_key(receptor_name, peptide_name)

            # The archive can hold more than one model per complex.
            # The record says the highest peptide pLDDT model was
            # kept, so the first match is the one to take and a
            # second would only duplicate the pair.
            if key in seen:
                continue
            seen.add(key)

            with archive.open(name) as handle:
                receptor_plddt, peptide_plddt = read_plddt(handle)

            if len(receptor_plddt) == 0 or len(peptide_plddt) == 0:
                continue

            r_index = np.zeros(0, dtype=np.int64)
            p_index = np.zeros(0, dtype=np.int64)
            if key in contacts:
                edges = contacts[key]
                r_index = np.asarray(edges[0], dtype=np.int64)
                p_index = np.asarray(edges[1], dtype=np.int64)
            else:
                no_contacts = no_contacts + 1

            record = {}
            record["pair"] = key
            record["receptor"] = receptor_name
            record["peptide"] = peptide_name
            record["rec_mean"] = float(receptor_plddt.mean())
            record["pep_mean"] = float(peptide_plddt.mean())
            record["rec_iface"] = interface_mean(receptor_plddt, r_index)
            record["pep_iface"] = interface_mean(peptide_plddt, p_index)
            record["pep_min"] = float(peptide_plddt.min())
            record["pep_max"] = float(peptide_plddt.max())
            rows.append(record)

            if len(rows) % REPORT_EVERY == 0:
                elapsed = (time.time() - started) / 60.0
                print("  parsed " + str(len(rows)) + " of about "
                      + str(len(known_pairs)) + "  ("
                      + ("%.1f" % elapsed) + " min)", flush=True)

    import pandas as pd

    table = pd.DataFrame(rows)
    table = table.sort_values(["receptor", "peptide"])
    table.to_csv(output_path, index=False)

    print()
    print("pairs written      : " + str(len(table)))
    print("missing from table : " + str(len(known_pairs) - len(table)))
    print("no contact record  : " + str(no_contacts))
    print("unmatched members  : " + str(unmatched))
    print("wall clock         : "
          + ("%.1f" % ((time.time() - started) / 60.0)) + " min")
    print("wrote              : " + output_path)

    if not args.keep:
        os.remove(archive_path)
        print("removed            : " + archive_path)

    # A quick sanity read. If peptide pLDDT already separates the
    # agonists from the rest, that shows up here before any training
    # happens at all.
    labels = {}
    binds_column = pairs["binds"].to_numpy()
    for row in range(len(pairs)):
        key = pair_key(receptor_column[row], peptide_column[row])
        labels[key] = bool(binds_column[row])

    positive = []
    negative = []
    for row in range(len(table)):
        key = table["pair"].iloc[row]
        value = table["pep_iface"].iloc[row]
        if labels.get(key, False):
            positive.append(value)
        else:
            negative.append(value)

    if len(positive) > 0 and len(negative) > 0:
        print()
        print("peptide interface pLDDT")
        print("  agonists  : " + ("%.2f" % float(np.mean(positive)))
              + "  (n " + str(len(positive)) + ")")
        print("  the rest  : " + ("%.2f" % float(np.mean(negative)))
              + "  (n " + str(len(negative)) + ")")


# Pair key -> the six scalars, scaled into a sane range for the model.
def load_confidence_features(output_path):
    import pandas as pd

    table = pd.read_csv(output_path)

    features = {}
    for row in range(len(table)):
        values = np.zeros(CONFIDENCE_DIM, dtype=np.float32)
        for position in range(len(COLUMNS)):
            values[position] = table[COLUMNS[position]].iloc[row]
        features[table["pair"].iloc[row]] = values / PLDDT_SCALE

    return features


if __name__ == "__main__":
    main()
