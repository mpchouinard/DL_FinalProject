# Sequence-only GPCR pocket masks from DeepTMHMM.
# No AlphaFold, no PDBs, no peptide-to-pocket distances.
#
# DeorphaNN STAR Methods: pocket residues are those within ±5 of every
# extracellular–membrane boundary. DeepTMHMM labels each residue
# O (outside), M (transmembrane), I (inside), S (signal).
# Residue j in the mask is the same index as embeddings/receptors_*.npz.
#
# Run it with:
#     python -m src.pocket
#
# If BioLib is down, upload Data/deeptmhmm/gpcrs.fasta at
# https://dtu.biolib.com/DeepTMHMM and drop the .3line file in
# Data/deeptmhmm/, then rerun.

import os
import time

import numpy as np
import pandas as pd


def read_sequence_csv(csv_path, name_column, sequence_column):
    table = pd.read_csv(csv_path)
    sequences = {}
    for row_number in range(len(table)):
        name = table[name_column].iloc[row_number]
        sequence = table[sequence_column].iloc[row_number]
        if not isinstance(name, str):
            continue
        if not isinstance(sequence, str):
            continue
        sequences[name] = sequence
    return sequences

POCKET_WINDOW = 5
EXTRACELLULAR = set("OS")
MEMBRANE = set("M")

SOURCES = [
    ("elegans", "C. Elegans GPCR.csv", "GPCR name", "GPCR sequence"),
    ("human", "HumanGPCRs.csv", "GPCR name", "GPCR sequence"),
    ("platynereis", "PlatynereisGPCRs.csv", "GPCR name", "GPCR sequence"),
]


def project_root():
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(here))


def data_paths(root=None):
    if root is None:
        root = project_root()
    data_folder = os.path.join(root, "Data")
    work_folder = os.path.join(data_folder, "deeptmhmm")
    return {
        "root": root,
        "data": data_folder,
        "work": work_folder,
        "fasta": os.path.join(work_folder, "gpcrs.fasta"),
        "csv": os.path.join(data_folder, "gpcr_pockets.csv"),
        "npz": os.path.join(data_folder, "gpcr_pockets.npz"),
    }


def load_gpcr_sequences(data_folder):
    sequences = {}
    species_of = {}
    for species, file_name, name_column, sequence_column in SOURCES:
        csv_path = os.path.join(data_folder, file_name)
        if not os.path.exists(csv_path):
            print("  missing " + csv_path + ", skipping")
            continue
        loaded = read_sequence_csv(csv_path, name_column, sequence_column)
        for name, sequence in loaded.items():
            if name in sequences:
                raise ValueError("duplicate GPCR name across CSVs: " + name)
            sequences[name] = sequence
            species_of[name] = species
        print("  " + species + ": " + str(len(loaded)) + " sequences")
    return sequences, species_of


def write_fasta(sequences, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as out_file:
        for name in sorted(sequences):
            out_file.write(">" + name + "\n")
            out_file.write(sequences[name] + "\n")


def parse_3line(path):
    with open(path) as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if len(lines) % 3 != 0:
        raise ValueError(path + " is not groups of header/sequence/topology")

    topologies = {}
    for i in range(0, len(lines), 3):
        header, sequence, topology = lines[i], lines[i + 1], lines[i + 2]
        if not header.startswith(">"):
            raise ValueError("expected FASTA header, got: " + header)
        name = header[1:].split()[0]
        if len(topology) != len(sequence):
            raise ValueError(
                "3line sequence/topology length mismatch for "
                + name
                + ": "
                + str(len(sequence))
                + " vs "
                + str(len(topology))
            )
        topologies[name] = topology
    return topologies


def find_3line(work_folder):
    matches = []
    for root, _, files in os.walk(work_folder):
        for file_name in files:
            if file_name.endswith(".3line"):
                matches.append(os.path.join(root, file_name))
    if not matches:
        return None
    preferred = [path for path in matches if path.endswith("predicted_topologies.3line")]
    if preferred:
        return preferred[0]
    return sorted(matches)[0]


def _job_text(data):
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def run_deeptmhmm(fasta_path, work_folder, max_retries=3, delay=5):
    try:
        import biolib
    except ImportError as exc:
        raise SystemExit(
            "pybiolib is not installed. pip install pybiolib, or upload "
            + fasta_path
            + " to https://dtu.biolib.com/DeepTMHMM and put the .3line file in "
            + work_folder
        ) from exc

    os.makedirs(work_folder, exist_ok=True)
    fasta_name = os.path.basename(fasta_path)
    deeptmhmm = biolib.load("DTU/DeepTMHMM")
    last_error = None
    for attempt in range(max_retries):
        previous_cwd = os.getcwd()
        try:
            # BioLib uploads detected file args into a Linux container. An
            # absolute Windows path becomes Data\deeptmhmm\gpcrs.fasta with
            # backslashes, DeepTMHMM cannot open it, and save_files then
            # silently writes nothing. Run from the FASTA directory so the
            # argument is just the basename.
            os.chdir(work_folder)
            job = deeptmhmm.cli(
                args=["--fasta", fasta_name],
                check=True,
                stream_logs=True,
            )
        except Exception as error:
            last_error = error
            print("DeepTMHMM failed (" + str(attempt + 1) + "/" + str(max_retries) + "): " + str(error))
            time.sleep(delay)
            continue
        finally:
            os.chdir(previous_cwd)

        outputs = []
        try:
            outputs = list(job.list_output_files())
        except Exception as error:
            print("could not list DeepTMHMM outputs: " + str(error))

        names = []
        for item in outputs:
            path = getattr(item, "path", None) or str(item)
            names.append(path)
        print("DeepTMHMM files: " + (", ".join(names) if names else "(none)"))

        if not names:
            stderr = _job_text(job.get_stderr())[-1000:]
            stdout = _job_text(job.get_stdout())[-1000:]
            last_error = RuntimeError(
                "DeepTMHMM finished with no output files. stderr:\n"
                + stderr
                + "\nstdout:\n"
                + stdout
            )
            print(last_error)
            time.sleep(delay)
            continue

        job.save_files(work_folder, overwrite=True)
        return

    raise RuntimeError("DeepTMHMM failed after retries: " + str(last_error))


def count_tm_helices(topology):
    count = 0
    in_helix = False
    for letter in topology:
        if letter in MEMBRANE:
            if not in_helix:
                count += 1
                in_helix = True
        else:
            in_helix = False
    return count


def is_canonical_gpcr(topology):
    if not topology:
        return False
    n_out = topology[0] in EXTRACELLULAR
    c_in = topology[-1] == "I"
    return count_tm_helices(topology) == 7 and n_out and c_in


def extracellular_indices(topology):
    return [i for i, letter in enumerate(topology) if letter in EXTRACELLULAR]


def pocket_indices(topology, window=POCKET_WINDOW):
    n = len(topology)
    boundary = set()
    for i in range(n - 1):
        left, right = topology[i], topology[i + 1]
        left_extra = left in EXTRACELLULAR
        right_extra = right in EXTRACELLULAR
        left_mem = left in MEMBRANE
        right_mem = right in MEMBRANE
        if (left_extra and right_mem) or (left_mem and right_extra):
            boundary.add(i)
            boundary.add(i + 1)

    keep = set()
    for index in boundary:
        lo = max(0, index - window)
        hi = min(n, index + window + 1)
        for j in range(lo, hi):
            keep.add(j)
    return sorted(keep)


def _check_pocket_rule():
    # Toy 7TM: N-out, three ECLs, C-in. Pocket is ±5 of O↔M cuts only.
    topology = (
        "O" * 10 + "M" * 20 + "I" * 10 + "M" * 20
        + "O" * 10 + "M" * 20 + "I" * 10 + "M" * 20
        + "O" * 10 + "M" * 20 + "I" * 10 + "M" * 20
        + "O" * 10 + "M" * 20 + "I" * 10
    )
    if count_tm_helices(topology) != 7:
        raise AssertionError("toy topology is not 7TM")
    if not is_canonical_gpcr(topology):
        raise AssertionError("toy topology should be a canonical GPCR")
    pocket = set(pocket_indices(topology))
    for index in range(4, 16):
        if index not in pocket:
            raise AssertionError("missing extracellular TM1 junction at " + str(index))
    for index in range(30, 40):
        if index in pocket:
            raise AssertionError("intracellular loop should not be pocket: " + str(index))


def ecl_or_pocket_indices(topology, window=POCKET_WINDOW):
    keep = set(extracellular_indices(topology))
    keep.update(pocket_indices(topology, window=window))
    return sorted(keep)


def annotations_to_masks(names, topologies):
    longest = 0
    for name in names:
        if len(topologies[name]) > longest:
            longest = len(topologies[name])

    lengths = np.zeros(len(names), dtype=np.int32)
    pocket = np.zeros((len(names), longest), dtype=bool)
    ecl = np.zeros((len(names), longest), dtype=bool)
    ecl_or_pocket = np.zeros((len(names), longest), dtype=bool)

    for row, name in enumerate(names):
        topology = topologies[name]
        length = len(topology)
        lengths[row] = length
        for index in pocket_indices(topology):
            pocket[row, index] = True
        for index in extracellular_indices(topology):
            ecl[row, index] = True
        for index in ecl_or_pocket_indices(topology):
            ecl_or_pocket[row, index] = True

    return lengths, pocket, ecl, ecl_or_pocket


def build_table(sequences, species_of, topologies):
    rows = []
    for name in sorted(sequences):
        if name not in topologies:
            raise ValueError("DeepTMHMM missing topology for " + name)
        sequence = sequences[name]
        topology = topologies[name]
        if len(topology) != len(sequence):
            raise ValueError(
                "topology length "
                + str(len(topology))
                + " != sequence length "
                + str(len(sequence))
                + " for "
                + name
            )
        pocket = pocket_indices(topology)
        ecl = extracellular_indices(topology)
        both = ecl_or_pocket_indices(topology)
        rows.append({
            "species": species_of[name],
            "GPCR name": name,
            "length": len(sequence),
            "n_tm": count_tm_helices(topology),
            "canonical_7tm": is_canonical_gpcr(topology),
            "n_pocket": len(pocket),
            "n_ecl": len(ecl),
            "n_ecl_or_pocket": len(both),
            "topology": topology,
            "pocket_indices": ",".join(str(i) for i in pocket),
            "ecl_or_pocket_indices": ",".join(str(i) for i in both),
        })
    return pd.DataFrame(rows)


def load_pockets(npz_path=None):
    if npz_path is None:
        npz_path = data_paths()["npz"]
    loaded = np.load(npz_path, allow_pickle=False)
    return {
        "names": loaded["names"].tolist(),
        "lengths": loaded["lengths"],
        "pocket": loaded["pocket"],
        "ecl": loaded["ecl"],
        "ecl_or_pocket": loaded["ecl_or_pocket"],
    }


def main():
    _check_pocket_rule()
    paths = data_paths()
    os.makedirs(paths["work"], exist_ok=True)

    print("Reading GPCR sequences.")
    sequences, species_of = load_gpcr_sequences(paths["data"])
    print("total: " + str(len(sequences)))
    write_fasta(sequences, paths["fasta"])
    print("wrote " + paths["fasta"])

    line_path = find_3line(paths["work"])
    if line_path is None:
        print("Running DeepTMHMM on sequences (no AlphaFold).")
        run_deeptmhmm(paths["fasta"], paths["work"])
        line_path = find_3line(paths["work"])
        if line_path is None:
            raise FileNotFoundError(
                "DeepTMHMM produced no .3line file in " + paths["work"]
            )
    else:
        print("Using cached topologies: " + line_path)

    topologies = parse_3line(line_path)
    table = build_table(sequences, species_of, topologies)
    table.to_csv(paths["csv"], index=False)
    print("wrote " + paths["csv"])

    names = table["GPCR name"].tolist()
    name_to_topology = {name: topologies[name] for name in names}
    lengths, pocket, ecl, ecl_or_pocket = annotations_to_masks(names, name_to_topology)
    np.savez_compressed(
        paths["npz"],
        names=np.array(names),
        lengths=lengths,
        pocket=pocket,
        ecl=ecl,
        ecl_or_pocket=ecl_or_pocket,
    )
    print("wrote " + paths["npz"] + "  " + str(pocket.shape))

    print("")
    print(table.groupby("species")[["n_tm", "n_pocket", "canonical_7tm"]].agg(
        {"n_tm": "mean", "n_pocket": "mean", "canonical_7tm": "sum"}
    ))
    n_bad = int((~table["canonical_7tm"]).sum())
    if n_bad:
        print("non-7TM (or wrong N/C orientation): " + str(n_bad))
        print(table.loc[~table["canonical_7tm"], ["species", "GPCR name", "n_tm"]].to_string(index=False))
    return table


if __name__ == "__main__":
    main()
