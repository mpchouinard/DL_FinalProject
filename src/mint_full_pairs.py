# Builds the full receptor and peptide pair list for MINT.
#
# Nate's src/mint_pairs.py builds a pilot set, which is every agonist plus
# one matched negative. That is about 900 rows at a 50 percent positive
# rate. Our real folds run at 2 percent, so pilot numbers cannot be
# compared against our 0.136 baseline or against DeorphaNN.
# This writes all 65 x 339 = 22035 pairs at the real rate.
#
# Same columns as the pilot CSV, so src/embed_mint.py reads it unchanged.
#
# Run it with:
#     python -m src.mint_full_pairs

import pickle
from pathlib import Path

from src.mint_pairs import project_root

# Columns src/embed_mint.py expects. Keep this order.
COLUMNS = [
    "GPCR name",
    "Peptide",
    "binds",
    "receptor_sequence",
    "peptide_sequence",
]


# Sticks the sequences onto every pair row.
# Blows up early if any name failed to match, because a silent NaN here
# turns into a confusing MINT crash hours into the embedding job.
def build_full_pairs(pairs, gpcr_seqs, peptide_seqs):
    full = pairs.copy()
    full["receptor_sequence"] = full["GPCR name"].map(gpcr_seqs)
    full["peptide_sequence"] = full["Peptide"].map(peptide_seqs)

    missing = full["receptor_sequence"].isna() | full["peptide_sequence"].isna()
    if missing.any():
        raise ValueError("pairs missing sequences: " + str(int(missing.sum())) + " rows")

    return full[COLUMNS]


def main():
    root = Path(project_root())
    pickle_path = root / "Data" / "c_elegans_preprocessed.pkl"
    out_path = root / "Data" / "mint_full_pairs.csv"

    with open(pickle_path, "rb") as handle:
        data = pickle.load(handle)

    full = build_full_pairs(data["pairs"], data["gpcr_seqs"], data["peptide_seqs"])
    full.to_csv(out_path, index=False)

    positives = int(full["binds"].sum())
    receptors = full["GPCR name"].nunique()
    peptides = full["Peptide"].nunique()

    longest = (full["receptor_sequence"].str.len() + full["peptide_sequence"].str.len()).max()

    print("wrote " + str(out_path))
    print("  receptors    " + str(receptors))
    print("  peptides     " + str(peptides))
    print("  rows         " + str(len(full)))
    print("  agonists     " + str(positives))
    print("  rate         %.2f percent" % (100.0 * positives / len(full)))
    print("  longest pair " + str(int(longest)) + " residues")


if __name__ == "__main__":
    main()
