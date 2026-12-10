# Extracts 3D pocket geometry, pLDDT confidence, and per-edge Arpeggio
# biophysical bond-type features from DeorphaNN's relaxed PDB archive.
#
#     python -m src.pdb_bond_features --contacts ~/deorphann/arpeggio
#
# Reuses DeorphaNN_training_relaxed-PDBs.zip (1.63 GB, downloaded into
# ~/deorphann/staging if not already present from confidence_features.py).
#
# For each complex, extracts:
#   1. 12 scalar confidence + 3D DeepTMHMM pocket geometry features:
#        6 pLDDT scalars (rec_mean, pep_mean, rec_iface, pep_iface, pep_min, pep_max)
#      + 6 geometry scalars (min_pocket_dist, mean_pocket_dist, in_pocket_frac,
#        log_edges, log_gpcr_iface, pep_iface_frac)
#   2. 10-d per-edge biophysical bond-type vector at every Arpeggio contact
#      (r, p): [hbond_polar, weak_polar, salt_bridge, same_charge, aromatic,
#      hydrophobic, vdw_close, clash, dist_decay, is_pocket_contact]
#   3. 10-d pair-level summary of those bond types (counts/fractions)
#
# Stored in embeddings/pdb_bond_features.h5 (grouped per receptor).

import argparse
import os
import pickle
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.arpeggio_graphs import load_contacts
from src.confidence_features import ARCHIVE_KEY, fetch_entry, split_member
from src.mint_pairs import pair_key, project_root
from src.pair_features import download_archive
from src.pocket import load_pockets

SCALAR_DIM = 12
EDGE_BOND_DIM = 10
SUMMARY_BOND_DIM = 10

SCALAR_COLUMNS = (
    "rec_mean",
    "pep_mean",
    "rec_iface",
    "pep_iface",
    "pep_min",
    "pep_max",
    "min_pocket_dist",
    "mean_pocket_dist",
    "in_pocket_frac",
    "log_edges",
    "log_gpcr_iface",
    "pep_iface_frac",
)

POS_RESIDUES = frozenset({"ARG", "LYS", "HIS"})
NEG_RESIDUES = frozenset({"ASP", "GLU"})
AROM_RESIDUES = frozenset({"PHE", "TYR", "TRP", "HIS"})
HYDROPHOBIC_RESIDUES = frozenset(
    {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
)
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
POLAR_ELEMENTS = frozenset({"N", "O", "S"})


def _parse_pdb_bytes(raw_bytes, needed_gpcr_indices):
    """Parses chain A (needed residues + all CA) and full chain B heavy atoms."""
    rec_ca_plddt = []
    rec_ca_xyz = []
    rec_res_atoms = {}  # res_idx -> (resname, list of (atom_name, elem, xyz))

    pep_ca_plddt = []
    pep_res_atoms = []  # list of (resname, plddt, list of (atom_name, elem, xyz))

    last_a_key = None
    a_idx = -1
    last_b_key = None
    b_idx = -1

    for line_b in raw_bytes.splitlines():
        if not line_b.startswith(b"ATOM"):
            continue
        line = line_b.decode("ascii", "ignore")
        if len(line) < 66:
            continue

        chain = line[21]
        if chain != "A" and chain != "B":
            continue

        atom_name = line[12:16].strip()
        # Skip hydrogens to keep distance checks fast and standard.
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if not elem:
            elem = atom_name[0]
        if elem == "H":
            continue

        resname = line[17:20].strip()
        res_key = line[22:27]
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        bfac_txt = line[60:66].strip()
        plddt = float(bfac_txt) if bfac_txt else 0.0

        if chain == "A":
            if res_key != last_a_key:
                last_a_key = res_key
                a_idx += 1
            if atom_name == "CA":
                rec_ca_plddt.append(plddt)
                rec_ca_xyz.append((x, y, z))
            if a_idx in needed_gpcr_indices:
                entry = rec_res_atoms.get(a_idx)
                if entry is None:
                    entry = (resname, [])
                    rec_res_atoms[a_idx] = entry
                entry[1].append((atom_name, elem, (x, y, z)))
        else:
            if res_key != last_b_key:
                last_b_key = res_key
                b_idx += 1
                pep_res_atoms.append((resname, plddt, []))
                pep_ca_plddt.append(plddt)
            if atom_name == "CA":
                pep_ca_plddt[b_idx] = plddt
            pep_res_atoms[b_idx][2].append((atom_name, elem, (x, y, z)))

    return (
        np.asarray(rec_ca_plddt, dtype=np.float32),
        np.asarray(rec_ca_xyz, dtype=np.float32),
        rec_res_atoms,
        np.asarray(pep_ca_plddt, dtype=np.float32),
        pep_res_atoms,
    )


def _bond_vector_for_edge(rec_entry, pep_entry, is_pocket):
    """Computes 10-d biophysical contact descriptor for one (r, p) residue pair."""
    vec = np.zeros(EDGE_BOND_DIM, dtype=np.float32)
    vec[9] = 1.0 if is_pocket else 0.0

    if rec_entry is None or pep_entry is None:
        return vec

    r_name, r_atoms = rec_entry
    p_name, _, p_atoms = pep_entry
    if not r_atoms or not p_atoms:
        return vec

    r_xyz = np.asarray([a[2] for a in r_atoms], dtype=np.float32)
    p_xyz = np.asarray([a[2] for a in p_atoms], dtype=np.float32)
    dists = np.linalg.norm(r_xyz[:, None, :] - p_xyz[None, :, :], axis=-1)
    min_d = float(dists.min())

    r_polar = np.asarray([a[1] in POLAR_ELEMENTS for a in r_atoms], dtype=bool)
    p_polar = np.asarray([a[1] in POLAR_ELEMENTS for a in p_atoms], dtype=bool)
    if r_polar.any() and p_polar.any():
        polar_min = float(dists[np.ix_(r_polar, p_polar)].min())
        if polar_min <= 3.5:
            vec[0] = 1.0  # hbond / strong polar
        if polar_min <= 4.5:
            vec[1] = 1.0  # weak polar

    r_pos, r_neg = r_name in POS_RESIDUES, r_name in NEG_RESIDUES
    p_pos, p_neg = p_name in POS_RESIDUES, p_name in NEG_RESIDUES
    if (r_pos and p_neg) or (r_neg and p_pos):
        if min_d <= 4.5:
            vec[2] = 1.0  # ionic / salt bridge
    elif (r_pos and p_pos) or (r_neg and p_neg):
        if min_d <= 5.0:
            vec[3] = 1.0  # same-charge proximity

    if r_name in AROM_RESIDUES and p_name in AROM_RESIDUES:
        r_side = np.asarray([a[0] not in BACKBONE_ATOMS for a in r_atoms], dtype=bool)
        p_side = np.asarray([a[0] not in BACKBONE_ATOMS for a in p_atoms], dtype=bool)
        if r_side.any() and p_side.any():
            if float(dists[np.ix_(r_side, p_side)].min()) <= 5.5:
                vec[4] = 1.0  # aromatic stacking / contact

    if r_name in HYDROPHOBIC_RESIDUES and p_name in HYDROPHOBIC_RESIDUES:
        r_c = np.asarray(
            [a[1] == "C" and a[0] not in BACKBONE_ATOMS for a in r_atoms],
            dtype=bool,
        )
        p_c = np.asarray(
            [a[1] == "C" and a[0] not in BACKBONE_ATOMS for a in p_atoms],
            dtype=bool,
        )
        if r_c.any() and p_c.any():
            if float(dists[np.ix_(r_c, p_c)].min()) <= 4.5:
                vec[5] = 1.0  # hydrophobic contact

    if min_d <= 4.0:
        vec[6] = 1.0  # close VdW
    if min_d < 2.2:
        vec[7] = 1.0  # steric clash
    vec[8] = float(np.exp(-min_d / 4.0))
    return vec


def compute_pair_features_from_pdb(raw_bytes, r_side, p_side, pocket_mask):
    """Extracts 12-d scalar, (E, 10) edge bond, and 10-d summary vectors."""
    pocket_indices = np.where(pocket_mask)[0] if pocket_mask is not None else np.zeros(0, dtype=np.int64)
    needed_gpcr = set(int(r) for r in r_side)
    rec_plddt, rec_ca, rec_atoms, pep_plddt, pep_atoms = _parse_pdb_bytes(
        raw_bytes, needed_gpcr
    )

    scalars = np.zeros(SCALAR_DIM, dtype=np.float32)
    n_edges = len(r_side)
    edge_bonds = np.zeros((n_edges, EDGE_BOND_DIM), dtype=np.float32)
    bond_summary = np.zeros(SUMMARY_BOND_DIM, dtype=np.float32)

    if len(rec_plddt) == 0 or len(pep_plddt) == 0:
        return scalars, edge_bonds, bond_summary

    # Confidence scalars scaled to [0, 1].
    scalars[0] = float(rec_plddt.mean()) / 100.0
    scalars[1] = float(pep_plddt.mean()) / 100.0
    if n_edges > 0:
        r_keep = r_side[r_side < len(rec_plddt)]
        p_keep = p_side[p_side < len(pep_plddt)]
        scalars[2] = (
            float(rec_plddt[r_keep].mean()) / 100.0
            if len(r_keep) > 0
            else scalars[0]
        )
        scalars[3] = (
            float(pep_plddt[p_keep].mean()) / 100.0
            if len(p_keep) > 0
            else scalars[1]
        )
    else:
        scalars[2] = scalars[0]
        scalars[3] = scalars[1]
    scalars[4] = float(pep_plddt.min()) / 100.0
    scalars[5] = float(pep_plddt.max()) / 100.0

    # 3D peptide-to-DeepTMHMM-pocket geometry.
    pep_centroids = []
    for _, _, atoms in pep_atoms:
        if atoms:
            pep_centroids.append(np.mean([a[2] for a in atoms], axis=0))
    pep_centroids = np.asarray(pep_centroids, dtype=np.float32)

    valid_pocket = pocket_indices[pocket_indices < len(rec_ca)]
    if len(pep_centroids) > 0 and len(valid_pocket) > 0:
        pkt_xyz = rec_ca[valid_pocket]
        d_mat = np.linalg.norm(
            pep_centroids[:, None, :] - pkt_xyz[None, :, :], axis=-1
        )
        per_pep_min = d_mat.min(axis=1)
        min_pkt_d = float(per_pep_min.min())
        mean_pkt_d = float(per_pep_min.mean())
        in_pkt_frac = float((per_pep_min <= 12.5).mean())
    else:
        min_pkt_d = 30.0
        mean_pkt_d = 30.0
        in_pkt_frac = 0.0

    scalars[6] = float(np.exp(-min_pkt_d / 10.0))
    scalars[7] = float(np.exp(-mean_pkt_d / 15.0))
    scalars[8] = in_pkt_frac
    scalars[9] = float(np.log1p(n_edges)) / 5.0
    scalars[10] = float(np.log1p(len(np.unique(r_side)))) / 4.0 if n_edges > 0 else 0.0
    scalars[11] = (
        float(len(np.unique(p_side)) / max(len(pep_plddt), 1))
        if n_edges > 0
        else 0.0
    )

    for idx in range(n_edges):
        r_idx = int(r_side[idx])
        p_idx = int(p_side[idx])
        rec_entry = rec_atoms.get(r_idx)
        pep_entry = pep_atoms[p_idx] if 0 <= p_idx < len(pep_atoms) else None
        is_pkt = (
            bool(pocket_mask[r_idx])
            if pocket_mask is not None and 0 <= r_idx < len(pocket_mask)
            else False
        )
        edge_bonds[idx] = _bond_vector_for_edge(rec_entry, pep_entry, is_pkt)

    if n_edges > 0:
        # Summary: fraction of edges with each type (0..7, 9) + max dist_decay.
        bond_summary[:8] = edge_bonds[:, :8].mean(axis=0)
        bond_summary[8] = edge_bonds[:, 8].max()
        bond_summary[9] = edge_bonds[:, 9].mean()

    return scalars, edge_bonds, bond_summary


def _worker_process_receptor(task):
    """Worker processing all PDB members for one receptor directly from zip."""
    archive_path, receptor_name, items, pocket_mask = task
    peptides = []
    scalar_rows = []
    bond_summary_rows = []
    edge_bond_blocks = []
    edge_offsets = [0]
    running = 0

    with zipfile.ZipFile(archive_path) as archive:
        for peptide_name, member_name, r_side, p_side in sorted(items):
            with archive.open(member_name) as handle:
                raw_bytes = handle.read()
            scalars, edge_bonds, bond_summary = compute_pair_features_from_pdb(
                raw_bytes, r_side, p_side, pocket_mask
            )
            peptides.append(peptide_name)
            scalar_rows.append(scalars)
            bond_summary_rows.append(bond_summary)
            edge_bond_blocks.append(edge_bonds)
            running += len(edge_bonds)
            edge_offsets.append(running)

    scalars_arr = (
        np.stack(scalar_rows, axis=0).astype(np.float32)
        if scalar_rows
        else np.zeros((0, SCALAR_DIM), dtype=np.float32)
    )
    summary_arr = (
        np.stack(bond_summary_rows, axis=0).astype(np.float32)
        if bond_summary_rows
        else np.zeros((0, SUMMARY_BOND_DIM), dtype=np.float32)
    )
    edge_arr = (
        np.concatenate(edge_bond_blocks, axis=0).astype(np.float32)
        if running > 0
        else np.zeros((0, EDGE_BOND_DIM), dtype=np.float32)
    )
    return (
        receptor_name,
        peptides,
        scalars_arr,
        summary_arr,
        edge_arr,
        np.asarray(edge_offsets, dtype=np.int64),
    )


def write_receptor(
    output_path,
    receptor_name,
    peptides,
    scalars_arr,
    summary_arr,
    edge_arr,
    edge_offsets,
):
    import h5py

    with h5py.File(output_path, "a") as handle:
        if receptor_name in handle:
            del handle[receptor_name]
        group = handle.create_group(receptor_name)
        group.create_dataset(
            "peptides",
            data=np.array(peptides, dtype=object),
            dtype=h5py.string_dtype(),
        )
        group.create_dataset(
            "scalars", data=scalars_arr, compression="gzip", compression_opts=4
        )
        group.create_dataset(
            "bond_summary",
            data=summary_arr,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset(
            "edge_bonds", data=edge_arr, compression="gzip", compression_opts=4
        )
        group.create_dataset("edge_offsets", data=edge_offsets)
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


def load_pdb_bond_features(output_path):
    """Loads PDB geometry/confidence scalars and per-edge bond vectors."""
    import h5py

    scalars_table = {}
    summary_table = {}
    edge_bonds_table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]
            peptides = group["peptides"][:]
            scalars = group["scalars"][:]
            summary = group["bond_summary"][:]
            edge_bonds = group["edge_bonds"][:]
            offsets = group["edge_offsets"][:]
            for pos in range(len(peptides)):
                pep = peptides[pos]
                if isinstance(pep, bytes):
                    pep = pep.decode("utf-8")
                key = pair_key(receptor_name, pep)
                scalars_table[key] = scalars[pos]
                summary_table[key] = summary[pos]
                e0, e1 = int(offsets[pos]), int(offsets[pos + 1])
                edge_bonds_table[key] = edge_bonds[e0:e1]
    return scalars_table, summary_table, edge_bonds_table


def main():
    root = project_root()
    parser = argparse.ArgumentParser(
        description="Extract PDB 3D geometry, pLDDT, and Arpeggio bond types"
    )
    parser.add_argument("--contacts", required=True)
    parser.add_argument(
        "--out",
        default=os.path.join(root, "embeddings", "pdb_bond_features.h5"),
    )
    parser.add_argument(
        "--staging",
        default=os.path.join(os.path.expanduser("~"), "deorphann", "staging"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(args.staging, exist_ok=True)

    with open(
        os.path.join(root, "Data", "c_elegans_preprocessed.pkl"), "rb"
    ) as handle:
        data = pickle.load(handle)

    pairs = data["pairs"]
    known_pairs = set(
        zip(
            pairs["GPCR name"].astype(str).to_numpy(),
            pairs["Peptide"].astype(str).to_numpy(),
        )
    )
    contacts, total_edges, dropped = load_contacts(
        os.path.expanduser(args.contacts),
        data["gpcr_seqs"],
        data["peptide_seqs"],
    )
    if dropped > 0:
        raise RuntimeError(f"dropped {dropped} out-of-range contacts")
    print(f"contacts: {len(contacts)} pairs ({total_edges} edges)")

    pockets = load_pockets(os.path.join(root, "Data", "gpcr_pockets.npz"))
    pocket_lookup = {
        name: pockets["pocket"][row, : int(pockets["lengths"][row])]
        for row, name in enumerate(pockets["names"])
    }

    entry = fetch_entry(ARCHIVE_KEY)
    archive_path = os.path.join(args.staging, ARCHIVE_KEY)
    if download_archive(entry, archive_path):
        print(f"downloaded {ARCHIVE_KEY}")
    else:
        print(f"using cached {archive_path}")

    by_receptor = {}
    seen = set()
    with zipfile.ZipFile(archive_path) as archive:
        for member_name in archive.namelist():
            found = split_member(member_name, known_pairs)
            if found is None:
                continue
            rec, pep = found
            key = pair_key(rec, pep)
            if key in seen:
                continue
            seen.add(key)
            r_side, p_side = contacts.get(
                key, (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
            )
            by_receptor.setdefault(rec, []).append(
                (pep, member_name, r_side, p_side)
            )

    done = finished_receptors(args.out)
    todo = [r for r in sorted(by_receptor) if r not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(
        f"receptors total={len(by_receptor)}  done={len(done)}  todo={len(todo)}"
    )

    tasks = [
        (archive_path, rec, by_receptor[rec], pocket_lookup.get(rec))
        for rec in todo
    ]
    started = time.time()
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for (
                rec,
                peps,
                scalars_arr,
                summary_arr,
                edge_arr,
                edge_offsets,
            ) in pool.map(_worker_process_receptor, tasks):
                write_receptor(
                    args.out,
                    rec,
                    peps,
                    scalars_arr,
                    summary_arr,
                    edge_arr,
                    edge_offsets,
                )
                print(
                    f"  {rec:<12s} {len(peps):4d} pairs  "
                    f"({(time.time() - started) / 60.0:.1f}m)",
                    flush=True,
                )
    else:
        for task in tasks:
            (
                rec,
                peps,
                scalars_arr,
                summary_arr,
                edge_arr,
                edge_offsets,
            ) = _worker_process_receptor(task)
            write_receptor(
                args.out,
                rec,
                peps,
                scalars_arr,
                summary_arr,
                edge_arr,
                edge_offsets,
            )
            print(
                f"  {rec:<12s} {len(peps):4d} pairs  "
                f"({(time.time() - started) / 60.0:.1f}m)",
                flush=True,
            )

    if not args.keep and os.path.exists(archive_path):
        os.remove(archive_path)

    print(f"Done. Cache written to {args.out}")


if __name__ == "__main__":
    main()
