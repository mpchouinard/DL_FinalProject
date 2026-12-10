# Pair-level contextualized MINT vectors (compatible with PooledESMModel at seq length 1).

import numpy as np
import torch

from src.mint_pairs import pair_key


def load_mint_pair_embeddings(npz_path):
    # allow_pickle: older npz files stored names as object arrays from pandas
    loaded = np.load(npz_path, allow_pickle=True)
    names_gpcr = [str(x) for x in loaded["gpcr_names"]]
    names_pep = [str(x) for x in loaded["peptide_names"]]
    keys = [str(x) for x in loaded["keys"]]
    return {
        "keys": keys,
        "index": {k: i for i, k in enumerate(keys)},
        "gpcr_names": names_gpcr,
        "peptide_names": names_pep,
        "binds": loaded["binds"],
        "rec_ctx": loaded["rec_ctx"],
        "pep_ctx": loaded["pep_ctx"],
    }


class MintPairEncoder:
    """Maps (gpcr_name, peptide_name) -> (rec_ctx, pep_ctx) as shape (B, 1, 1280)."""

    def __init__(self, npz_path, device="cpu"):
        self.device = device
        self.data = load_mint_pair_embeddings(npz_path)
        self.index = self.data["index"]
        self.rec_ctx = torch.as_tensor(self.data["rec_ctx"], device=device)
        self.pep_ctx = torch.as_tensor(self.data["pep_ctx"], device=device)
        self.width = self.rec_ctx.shape[-1]

    @property
    def keys(self):
        return set(self.index.keys())

    def batch(self, receptor_names, peptide_names):
        rows = []
        for gpcr, pep in zip(receptor_names, peptide_names):
            key = pair_key(gpcr, pep)
            if key not in self.index:
                raise KeyError(f"pair not in MINT cache: {gpcr} / {pep}")
            rows.append(self.index[key])
        rows = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        rec = self.rec_ctx[rows].unsqueeze(1)
        pep = self.pep_ctx[rows].unsqueeze(1)
        ones = torch.ones(len(rows), device=self.device, dtype=torch.long)
        return rec, ones, pep, ones