# Cross attention restricted to DeorphaNN's Arpeggio contacts.
#
# Our current model lets every peptide residue attend to every receptor
# residue inside a pocket mask. That mask is the same for all 339
# peptides on a receptor, so it says nothing about a particular pair.
# Arpeggio gives a different mask per pair, built from the predicted
# complex, so the model is told exactly which residues touch.
#
# This reuses the cached ESM-2 embeddings. No new embedding run needed.
#
# The one real trap is empty rows. Pairs average about 30 contacts over
# roughly 12 peptide residues, so plenty of peptide residues touch
# nothing. A softmax over an all blocked row returns NaN and poisons the
# whole batch. Those rows fall back to attending over the full receptor.

import torch
from torch import nn

from src.mint_pairs import pair_key


# Builds the dense (batch, peptide, receptor) contact mask for a batch.
# True means that peptide residue touches that receptor residue.
class ContactMaskBuilder:
    def __init__(self, contacts, device="cpu"):
        self.contacts = contacts
        self.device = device

    def missing(self, receptor_names, peptide_names):
        count = 0
        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.contacts:
                count = count + 1
        return count

    def build(self, receptor_names, peptide_names, peptide_width, receptor_width):
        mask = torch.zeros(
            (len(receptor_names), peptide_width, receptor_width),
            dtype=torch.bool,
            device=self.device,
        )

        for position in range(len(receptor_names)):
            key = pair_key(receptor_names[position], peptide_names[position])
            if key not in self.contacts:
                continue

            receptor_index = self.contacts[key][0]
            peptide_index = self.contacts[key][1]
            if len(receptor_index) == 0:
                continue

            rows = torch.as_tensor(peptide_index, dtype=torch.long, device=self.device)
            columns = torch.as_tensor(receptor_index, dtype=torch.long, device=self.device)

            # A batch is padded to its longest member, which can be
            # shorter than the full sequence. Drop anything past the edge.
            keep = (rows < peptide_width) & (columns < receptor_width)
            rows = rows[keep]
            columns = columns[keep]

            mask[position, rows, columns] = True

        return mask


def masked_mean(values, padding_mask):
    # padding_mask is True where a row is padding.
    valid = (~padding_mask).unsqueeze(-1)
    return (values * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


class ContactAttentionModel(nn.Module):
    def __init__(self, input_dim=1280, embedding_dim=128, num_heads=4,
                 hidden_dim=64, dropout=0.1, use_contacts=True):
        super().__init__()

        # Off means plain cross attention over the whole receptor. That is
        # the control arm, so the only thing changing is the mask.
        self.use_contacts = use_contacts
        self.num_heads = num_heads

        self.receptor_proj = nn.Linear(input_dim, embedding_dim)
        self.peptide_proj = nn.Linear(input_dim, embedding_dim)
        self.receptor_norm = nn.LayerNorm(embedding_dim)
        self.peptide_norm = nn.LayerNorm(embedding_dim)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attended_norm = nn.LayerNorm(embedding_dim)
        self.attended_dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(3 * embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, receptor_residues, peptide_residues, receptor_lengths,
                peptide_lengths, contact_mask=None):
        dtype = self.cross_attention.in_proj_weight.dtype
        receptor_residues = receptor_residues.to(dtype=dtype)
        peptide_residues = peptide_residues.to(dtype=dtype)

        device = receptor_residues.device
        receptor_lengths = torch.as_tensor(receptor_lengths, device=device)
        peptide_lengths = torch.as_tensor(peptide_lengths, device=device)

        receptor_width = receptor_residues.size(1)
        peptide_width = peptide_residues.size(1)

        receptor_padding = (
            torch.arange(receptor_width, device=device)[None, :]
            >= receptor_lengths[:, None]
        )
        peptide_padding = (
            torch.arange(peptide_width, device=device)[None, :]
            >= peptide_lengths[:, None]
        )

        receptor = self.receptor_norm(self.receptor_proj(receptor_residues))
        peptide = self.peptide_norm(self.peptide_proj(peptide_residues))

        attention_mask = None
        if self.use_contacts and contact_mask is not None:
            valid = ~receptor_padding
            allowed = contact_mask & valid.unsqueeze(1)

            # Peptide residues that touch nothing would give an all
            # blocked softmax row, which comes back NaN. Let those rows
            # see the whole receptor instead.
            fallback = valid.unsqueeze(1).expand_as(allowed)
            empty = ~allowed.any(dim=-1, keepdim=True)
            allowed = torch.where(empty, fallback, allowed)

            # MultiheadAttention wants True where attention is blocked,
            # and one mask per head stacked on the batch axis.
            blocked = ~allowed
            blocked = blocked.repeat_interleave(self.num_heads, dim=0)
            attention_mask = blocked

        attended, _ = self.cross_attention(
            query=peptide,
            key=receptor,
            value=receptor,
            key_padding_mask=receptor_padding,
            attn_mask=attention_mask,
            need_weights=False,
        )
        attended = self.attended_norm(peptide + self.attended_dropout(attended))

        peptide_pool = masked_mean(peptide, peptide_padding)
        receptor_pool = masked_mean(receptor, receptor_padding)
        attended_pool = masked_mean(attended, peptide_padding)

        features = torch.cat([peptide_pool, receptor_pool, attended_pool], dim=-1)
        return self.classifier(features).squeeze(-1)
