# Lookup precomputed per-residue ESM-2 embeddings by protein name.

import torch

from src.embed import load_embeddings


class CachedEncoder:
    """Looks up precomputed (frozen) ESM-2 embeddings by name."""

    def __init__(self, tag="650M", device="cpu", folder="embeddings"):
        self.device = device
        self.tables = {}
        for kind, file_prefix in [("receptor", "receptors"), ("peptide", "peptides")]:
            loaded = load_embeddings(f"{folder}/{file_prefix}_{tag}.npz")
            self.tables[kind] = {
                "row": {name: i for i, name in enumerate(loaded["names"])},
                "lengths": torch.as_tensor(loaded["lengths"], dtype=torch.long, device=device),
                "residues": torch.as_tensor(loaded["residues"], device=device),
            }

    def __call__(self, kind, names):
        table = self.tables[kind]
        rows = torch.as_tensor(
            [table["row"][name] for name in names], device=self.device
        )
        lengths = table["lengths"][rows]
        longest = int(lengths.max())
        return table["residues"][rows, :longest], lengths