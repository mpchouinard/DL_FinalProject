"""Generate peptide SMILES, ChemBERTa embeddings, and physicochemical descriptors.

Usage:
    python -u -m src.chem_features

Outputs:
    embeddings/peptide_chem.npz  (keys: names, chemberta, physchem, smiles)
"""

import argparse
import csv
import os

import numpy as np

from src.mint_pairs import project_root

# Standard L-amino-acid residue SMILES fragments (N-to-C backbone + side chain).
# Each entry is (prefix_before_C_alpha_to_carbonyl, side_chain_branch) or full
# residue unit ready to join with peptide amide bonds.
# Using canonical N[C@@H](R)C(=O) units; Proline is N1CCC[C@H]1C(=O).
AA_RESIDUE_SMILES = {
    "A": "N[C@@H](C)C(=O)",
    "R": "N[C@@H](CCCNC(=N)N)C(=O)",
    "N": "N[C@@H](CC(=O)N)C(=O)",
    "D": "N[C@@H](CC(=O)O)C(=O)",
    "C": "N[C@@H](CS)C(=O)",
    "Q": "N[C@@H](CCC(=O)N)C(=O)",
    "E": "N[C@@H](CCC(=O)O)C(=O)",
    "G": "NCC(=O)",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)",
    "I": "N[C@@H]([C@@H](C)CC)C(=O)",
    "L": "N[C@@H](CC(C)C)C(=O)",
    "K": "N[C@@H](CCCCN)C(=O)",
    "M": "N[C@@H](CCSC)C(=O)",
    "F": "N[C@@H](Cc1ccccc1)C(=O)",
    "P": "N1CCC[C@H]1C(=O)",
    "S": "N[C@@H](CO)C(=O)",
    "T": "N[C@@H]([C@H](O)C)C(=O)",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)",
    "V": "N[C@@H](C(C)C)C(=O)",
}

# Residue atom counts (C, H, N, O, S) in peptide-bound form (-H2O), plus
# Kyte-Doolittle hydrophobicity, residue mass, and formal charge at pH 7.4.
AA_PROPS = {
    "A": (3, 5, 1, 1, 0, 1.8, 71.08, 0.0),
    "R": (6, 12, 4, 1, 0, -4.5, 156.19, 1.0),
    "N": (4, 6, 2, 2, 0, -3.5, 114.10, 0.0),
    "D": (4, 5, 1, 3, 0, -3.5, 115.09, -1.0),
    "C": (3, 5, 1, 1, 1, 2.5, 103.14, 0.0),
    "Q": (5, 8, 2, 2, 0, -3.5, 128.13, 0.0),
    "E": (5, 7, 1, 3, 0, -3.5, 129.12, -1.0),
    "G": (2, 3, 1, 1, 0, -0.4, 57.05, 0.0),
    "H": (6, 7, 3, 1, 0, -3.2, 137.14, 0.1),
    "I": (6, 11, 1, 1, 0, 4.5, 113.16, 0.0),
    "L": (6, 11, 1, 1, 0, 3.8, 113.16, 0.0),
    "K": (6, 12, 2, 1, 0, -3.9, 128.17, 1.0),
    "M": (5, 9, 1, 1, 1, 1.9, 131.19, 0.0),
    "F": (9, 9, 1, 1, 0, 2.8, 147.18, 0.0),
    "P": (5, 7, 1, 1, 0, -1.6, 97.12, 0.0),
    "S": (3, 5, 1, 2, 0, -0.8, 87.08, 0.0),
    "T": (4, 7, 1, 2, 0, -0.7, 101.11, 0.0),
    "W": (11, 10, 2, 1, 0, -0.9, 186.21, 0.0),
    "Y": (9, 9, 1, 2, 0, -1.3, 163.18, 0.0),
    "V": (5, 9, 1, 1, 0, 4.2, 99.13, 0.0),
}

AROMATIC_AAS = set("FWYH")
HBOND_DONOR_AAS = set("RNQHKSTWY")
HBOND_ACCEPTOR_AAS = set("NDQEHSTY")

DEFAULT_CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MLM"


def peptide_to_smiles(seq, name=""):
    """Convert a linear peptide sequence to a valid SMILES string."""
    seq = seq.strip().upper()
    parts = []
    # Note: pyroFLP / pyroNLP peptides have N-terminal pyroglutamate (pGlu)
    # when annotated; prepend pyroglutamyl ring if name starts with 'pyro'.
    if name.lower().startswith("pyro"):
        parts.append("O=C1CC[C@H](N1)C(=O)")
    for aa in seq:
        unit = AA_RESIDUE_SMILES.get(aa)
        if unit is not None:
            parts.append(unit)
    if not parts:
        return "C"
    return "".join(parts) + "O"


def peptide_physchem(seq, name=""):
    """Compute 20-d physicochemical and atomic descriptors for a peptide."""
    seq = seq.strip().upper()
    n = max(len(seq), 1)
    c = h = ni = o = s = 0.0
    gravy = mass = charge = 0.0
    arom = hbd = hba = pro = gly = cys = 0.0

    for aa in seq:
        props = AA_PROPS.get(aa)
        if props is None:
            continue
        ac, ah, an, ao, as_, kd, mw, ch = props
        c += ac
        h += ah
        ni += an
        o += ao
        s += as_
        gravy += kd
        mass += mw
        charge += ch
        if aa in AROMATIC_AAS:
            arom += 1.0
        if aa in HBOND_DONOR_AAS:
            hbd += 1.0
        if aa in HBOND_ACCEPTOR_AAS:
            hba += 1.0
        if aa == "P":
            pro += 1.0
        elif aa == "G":
            gly += 1.0
        elif aa == "C":
            cys += 1.0

    mass += 18.015  # H2O termini
    heavy = max(c + ni + o + s, 1.0)
    is_pyro = 1.0 if name.lower().startswith("pyro") else 0.0
    is_flp = 1.0 if "FLP-" in name else 0.0
    is_nlp = 1.0 if "NLP-" in name else 0.0

    return np.array(
        [
            np.log1p(n),
            np.log1p(mass),
            np.log1p(heavy),
            c / heavy,
            ni / heavy,
            o / heavy,
            s / max(n, 1),
            ni / max(c, 1.0),
            o / max(c, 1.0),
            gravy / n,
            charge / n,
            abs(charge) / n,
            arom / n,
            hbd / n,
            hba / n,
            pro / n,
            gly / n,
            cys / n,
            is_pyro,
            is_flp - is_nlp,
        ],
        dtype=np.float32,
    )


def load_peptide_sequences(csv_path):
    """Read (Peptide name, Peptide sequence) pairs from C. Elegans Peptides.csv."""
    peptides = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = (row.get("Peptide name") or "").strip()
            seq = (row.get("Peptide sequence") or "").strip()
            if name and seq:
                peptides[name] = seq
    return peptides


def compute_chemberta_embeddings(smiles_list, model_name=DEFAULT_CHEMBERTA_MODEL, batch_size=32):
    """Encode SMILES strings with a pretrained ChemBERTa model (mean-pooled)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading ChemBERTa model {model_name} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embs = []
    with torch.no_grad():
        for start in range(0, len(smiles_list), batch_size):
            batch_smiles = smiles_list[start : start + batch_size]
            enc = tokenizer(
                batch_smiles,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            all_embs.append(pooled.cpu().numpy().astype(np.float32))

    return np.concatenate(all_embs, axis=0)


def load_chem_features(npz_path):
    """Load cached peptide chemical features as {peptide_name: (chemberta_vec, physchem_vec)}."""
    data = np.load(npz_path, allow_pickle=False)
    names = data["names"]
    chemberta = data["chemberta"].astype(np.float32)
    physchem = data["physchem"].astype(np.float32)
    table = {}
    for i, name in enumerate(names):
        table[str(name)] = (chemberta[i], physchem[i])
    return table


def main():
    root = project_root()
    parser = argparse.ArgumentParser(description="Build peptide SMILES + ChemBERTa cache.")
    parser.add_argument(
        "--csv",
        default=os.path.join(root, "Data", "C. Elegans Peptides.csv"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(root, "embeddings", "peptide_chem.npz"),
    )
    parser.add_argument("--model", default=DEFAULT_CHEMBERTA_MODEL)
    args = parser.parse_args()

    peptides = load_peptide_sequences(args.csv)
    names = sorted(peptides.keys())
    smiles_list = [peptide_to_smiles(peptides[k], name=k) for k in names]
    physchem = np.stack([peptide_physchem(peptides[k], name=k) for k in names], axis=0)
    chemberta = compute_chemberta_embeddings(smiles_list, model_name=args.model)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(
        args.out,
        names=np.array(names),
        smiles=np.array(smiles_list),
        chemberta=chemberta,
        physchem=physchem,
    )
    print(
        f"Saved {len(names)} peptides to {args.out} "
        f"(chemberta={chemberta.shape}, physchem={physchem.shape})",
        flush=True,
    )


if __name__ == "__main__":
    main()
