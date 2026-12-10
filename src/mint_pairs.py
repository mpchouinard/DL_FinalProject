# Build the MINT pilot pair list: all agonists + one matched negative each.
#
#     python -m src.mint_pairs

import os
import pickle
from pathlib import Path

import pandas as pd


def project_root():
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(here))


def pair_key(gpcr_name, peptide_name):
    return f"{gpcr_name}\0{peptide_name}"


def build_pilot_pairs(pairs, gpcr_seqs, peptide_seqs, seed=42):
    """Agonist rows plus one random non-binding peptide on the same receptor per agonist."""
    agonists = pairs[pairs["binds"]].copy()
    negatives = pairs[~pairs["binds"]]

    sampled_neg_rows = []
    for i, (_, row) in enumerate(agonists.iterrows()):
        gpcr = row["GPCR name"]
        pool = negatives[negatives["GPCR name"] == gpcr]
        if pool.empty:
            continue
        neg = pool.sample(1, random_state=seed + i)
        sampled_neg_rows.append(neg.iloc[0])

    pilot = pd.concat([agonists, pd.DataFrame(sampled_neg_rows)], ignore_index=True)
    pilot = pilot.drop_duplicates(subset=["GPCR name", "Peptide"], keep="first")

    pilot["receptor_sequence"] = pilot["GPCR name"].map(gpcr_seqs)
    pilot["peptide_sequence"] = pilot["Peptide"].map(peptide_seqs)
    missing = pilot["receptor_sequence"].isna() | pilot["peptide_sequence"].isna()
    if missing.any():
        raise ValueError(f"pilot pairs missing sequences: {int(missing.sum())} rows")

    return pilot[
        [
            "GPCR name",
            "Peptide",
            "binds",
            "receptor_sequence",
            "peptide_sequence",
        ]
    ]


def filter_pairs_to_keys(pairs_df, keys):
    """Keep only rows whose (GPCR name, Peptide) appears in keys."""
    key_set = set(keys)
    mask = pairs_df.apply(
        lambda r: pair_key(r["GPCR name"], r["Peptide"]) in key_set, axis=1
    )
    return pairs_df.loc[mask].reset_index(drop=True)


def filter_fold_to_pilot(fold, keys):
    """Return a copy of fold dict splits intersected with mint pilot keys."""
    out = dict(fold)
    for split in ("train", "hyperparameter_tuning", "test", "train_hpt", "train_full"):
        if split in out:
            out[split] = filter_pairs_to_keys(out[split], keys)
    return out


def main():
    root = project_root()
    pickle_path = Path(root) / "Data" / "c_elegans_preprocessed.pkl"
    out_path = Path(root) / "Data" / "mint_pilot_pairs.csv"

    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    pilot = build_pilot_pairs(
        data["pairs"], data["gpcr_seqs"], data["peptide_seqs"], seed=42
    )
    pilot.to_csv(out_path, index=False)
    n_pos = int(pilot["binds"].sum())
    print(f"wrote {out_path}  rows={len(pilot)}  agonists={n_pos}  negatives={len(pilot) - n_pos}")


if __name__ == "__main__":
    main()