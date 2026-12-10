# BindPred-style pooled head shared by CrossAttentionTraining and MintPilot.

import torch
from torch import nn


def masked_mean(values, padding_mask):
    """padding_mask is True where a row is padding."""
    valid = (~padding_mask).unsqueeze(-1)
    return (values * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


class PooledESMModel(nn.Module):
    """Mean-pool each chain, concat with optional elementwise product, MLP."""

    def __init__(
        self,
        input_dim=1280,
        hidden_dim=64,
        dropout=0.1,
        use_pocket_mask=False,
        use_product=True,
        mask_field="ecl_or_pocket",
    ):
        super().__init__()
        self.use_pocket_mask = use_pocket_mask
        self.use_product = use_product
        self.mask_field = mask_field
        self.receptor_norm = nn.LayerNorm(input_dim)
        self.peptide_norm = nn.LayerNorm(input_dim)
        n_features = 3 if use_product else 2
        self.classifier = nn.Sequential(
            nn.Linear(n_features * input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, receptor_residues, peptide_residues, receptor_lengths, peptide_lengths, keep=None
    ):
        dtype = self.classifier[0].weight.dtype
        receptor_residues = receptor_residues.to(dtype=dtype)
        peptide_residues = peptide_residues.to(dtype=dtype)
        receptor_lengths = torch.as_tensor(
            receptor_lengths, device=receptor_residues.device
        )
        peptide_lengths = torch.as_tensor(
            peptide_lengths, device=peptide_residues.device
        )

        receptor_padding = (
            torch.arange(receptor_residues.size(1), device=receptor_residues.device)[
                None, :
            ]
            >= receptor_lengths[:, None]
        )
        peptide_padding = (
            torch.arange(peptide_residues.size(1), device=peptide_residues.device)[
                None, :
            ]
            >= peptide_lengths[:, None]
        )

        rec_pool_mask = receptor_padding
        if keep is not None:
            keep = keep[:, : receptor_residues.size(1)].to(
                device=receptor_residues.device, dtype=torch.bool
            )
            if keep.size(1) < receptor_residues.size(1):
                extra = receptor_residues.size(1) - keep.size(1)
                keep = torch.nn.functional.pad(keep, (0, extra), value=False)
            allowed = keep & ~receptor_padding
            empty = ~allowed.any(dim=1)
            rec_pool_mask = receptor_padding | ~keep
            if empty.any():
                rec_pool_mask = rec_pool_mask.clone()
                rec_pool_mask[empty] = receptor_padding[empty]

        pep = masked_mean(self.peptide_norm(peptide_residues), peptide_padding)
        rec = masked_mean(self.receptor_norm(receptor_residues), rec_pool_mask)
        parts = [pep, rec]
        if self.use_product:
            parts.append(pep * rec)
        pair_features = torch.cat(parts, dim=-1)
        return self.classifier(pair_features).squeeze(-1)