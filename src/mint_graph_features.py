# Extracts per-residue MINT node features and cross-chain attention edge
# features at DeorphaNN's Arpeggio contacts for all 22,035 pairs.
#
#     python -m src.mint_graph_features --contacts ~/deorphann/arpeggio
#
# Unlike src/embed_mint.py (which uses MINTWrapper to average each chain
# into a single 1280-d vector), this calls wrapper.model directly with
# repr_layers=[33] and need_head_weights=True, keeping:
#   - 1280-d layer-33 hidden states for every peptide residue and every
#     Arpeggio-contacted GPCR residue
#   - 660-d (33 layers x 20 heads) symmetrized cross-chain attention
#     weights at each undirected Arpeggio contact (r, p)
#
# Only interface GPCR residues and Arpeggio contact edges are saved, so
# the full 22,035-pair cache fits in ~1-2 GB of gzipped HDF5 instead of
# tens of gigabytes. Resumable per receptor (same pattern as
# src/pair_features.py).

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.arpeggio_graphs import load_contacts
from src.embed_mint import import_mint, pick_device, resolve_mint_paths
from src.mint_pairs import pair_key, project_root

NODE_DIM = 1280
EDGE_DIM = 660  # 33 layers x 20 attention heads


class ReceptorPairDataset(Dataset):
    def __init__(self, receptor_seq, peptide_names, peptide_seqs):
        self.receptor_seq = receptor_seq
        self.peptide_names = list(peptide_names)
        self.peptide_seqs = peptide_seqs

    def __len__(self):
        return len(self.peptide_names)

    def __getitem__(self, index):
        peptide_name = self.peptide_names[index]
        return self.receptor_seq, self.peptide_seqs[peptide_name]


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


def write_receptor(
    output_path,
    receptor_name,
    kept_peptides,
    gpcr_node_features,
    gpcr_node_indices,
    gpcr_node_offsets,
    pep_node_features,
    pep_node_offsets,
    edge_features,
    edge_pairs,
    edge_offsets,
):
    import h5py

    with h5py.File(output_path, "a") as handle:
        if receptor_name in handle:
            del handle[receptor_name]

        group = handle.create_group(receptor_name)
        group.create_dataset(
            "peptides",
            data=np.array(kept_peptides, dtype=object),
            dtype=h5py.string_dtype(),
        )
        group.create_dataset(
            "gpcr_node_features",
            data=gpcr_node_features,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset(
            "gpcr_node_indices",
            data=gpcr_node_indices,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset("gpcr_node_offsets", data=gpcr_node_offsets)
        group.create_dataset(
            "pep_node_features",
            data=pep_node_features,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset("pep_node_offsets", data=pep_node_offsets)
        group.create_dataset(
            "edge_features",
            data=edge_features,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset(
            "edge_pairs",
            data=edge_pairs,
            compression="gzip",
            compression_opts=4,
        )
        group.create_dataset("edge_offsets", data=edge_offsets)
        group.attrs["complete"] = True


def load_mint_graph_features(output_path):
    """Loads cached MINT node and edge features keyed by pair_key(gpcr, peptide)."""
    import h5py

    table = {}
    with h5py.File(output_path, "r") as handle:
        for receptor_name in handle:
            group = handle[receptor_name]
            peptides = group["peptides"][:]
            gpcr_feats = group["gpcr_node_features"][:]
            gpcr_indices = group["gpcr_node_indices"][:]
            gpcr_offsets = group["gpcr_node_offsets"][:]
            pep_feats = group["pep_node_features"][:]
            pep_offsets = group["pep_node_offsets"][:]
            edge_feats = group["edge_features"][:]
            edge_pairs = group["edge_pairs"][:]
            edge_offsets = group["edge_offsets"][:]

            for pos in range(len(peptides)):
                peptide_name = peptides[pos]
                if isinstance(peptide_name, bytes):
                    peptide_name = peptide_name.decode("utf-8")

                g0, g1 = int(gpcr_offsets[pos]), int(gpcr_offsets[pos + 1])
                p0, p1 = int(pep_offsets[pos]), int(pep_offsets[pos + 1])
                e0, e1 = int(edge_offsets[pos]), int(edge_offsets[pos + 1])

                table[pair_key(receptor_name, peptide_name)] = {
                    "gpcr_feats": gpcr_feats[g0:g1],
                    "gpcr_indices": gpcr_indices[g0:g1],
                    "pep_feats": pep_feats[p0:p1],
                    "edge_feats": edge_feats[e0:e1],
                    "edge_pairs": edge_pairs[e0:e1],
                }
    return table


def _slice_pair_from_batch(
    reps,
    attns,
    rec_width,
    rec_len,
    pep_len,
    r_side,
    p_side,
):
    """Slices MINT residue embeddings and symmetrized cross-chain attentions."""
    # Token layout from CollateFn:
    #   chain 0: [<cls>, r_0, ..., r_{L_r-1}, <eos>, pad...]  (width = rec_width)
    #   chain 1: [<cls>, p_0, ..., p_{L_p-1}, <eos>, pad...]
    is_tensor = torch.is_tensor(reps)

    if is_tensor:
        pep_feats = (
            reps[rec_width + 1 : rec_width + 1 + pep_len]
            .to(dtype=torch.float16)
            .cpu()
            .numpy()
        )
    else:
        pep_feats = reps[rec_width + 1 : rec_width + 1 + pep_len].astype(np.float16)

    if len(r_side) == 0:
        return (
            np.zeros((0, NODE_DIM), dtype=np.float16),
            np.zeros((0,), dtype=np.int32),
            pep_feats,
            np.zeros((0, EDGE_DIM), dtype=np.float16),
            np.zeros((0, 2), dtype=np.int32),
        )

    unique_r = np.unique(r_side).astype(np.int32)
    edge_pairs = np.stack([r_side, p_side], axis=1).astype(np.int32)

    if is_tensor:
        dev = reps.device
        rec_idx_t = torch.as_tensor(1 + unique_r, dtype=torch.long, device=dev)
        rec_feats = reps[rec_idx_t].to(dtype=torch.float16).cpu().numpy()

        rt = torch.as_tensor(1 + r_side, dtype=torch.long, device=dev)
        pt = torch.as_tensor(rec_width + 1 + p_side, dtype=torch.long, device=dev)
        # attns is (33, 20, T, T) on GPU; slice only contact pairs before D2H copy.
        e_rp = attns[:, :, rt, pt]
        e_pr = attns[:, :, pt, rt]
        sym = 0.5 * (e_rp + e_pr)
        edge_feats = (
            sym.reshape(-1, len(r_side))
            .transpose(0, 1)
            .to(dtype=torch.float16)
            .cpu()
            .numpy()
        )
    else:
        rec_feats = reps[1 + unique_r].astype(np.float16)
        rt = 1 + r_side.astype(np.int64)
        pt = rec_width + 1 + p_side.astype(np.int64)
        # Symmetrized cross-chain attention weights (660,) matching DeorphaNN's P_int.
        e_rp = attns[:, rt, pt]
        e_pr = attns[:, pt, rt]
        edge_feats = (0.5 * (e_rp + e_pr)).T.astype(np.float16)

    return rec_feats, unique_r, pep_feats, edge_feats, edge_pairs


def _verify_token_layout(chains, chain_ids, model, rec_len, pep_lens):
    """Asserts CollateFn token positions match our 1+r and rec_width+1+p offsets."""
    rec_width = int((chain_ids[0] == 0).sum().item())
    for b, pep_len in enumerate(pep_lens):
        if int(chains[b, 0].item()) != model.cls_idx:
            raise AssertionError("expected <cls> at token 0")
        if int(chains[b, rec_len + 1].item()) != model.eos_idx:
            raise AssertionError("expected <eos> after receptor sequence")
        if int(chains[b, rec_width].item()) != model.cls_idx:
            raise AssertionError("expected <cls> at start of peptide chain")
        if int(chains[b, rec_width + pep_len + 1].item()) != model.eos_idx:
            raise AssertionError("expected <eos> after peptide sequence")


def extract_receptor(
    wrapper,
    CollateFn,
    receptor_name,
    receptor_seq,
    peptide_names,
    peptide_seqs,
    contacts,
    device,
    batch_size=2,
    verify_first=False,
):
    dataset = ReceptorPairDataset(receptor_seq, peptide_names, peptide_seqs)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=CollateFn(truncation_seq_length=None),
    )

    rec_len = len(receptor_seq)
    gpcr_feat_blocks = []
    gpcr_idx_blocks = []
    gpcr_offsets = [0]
    pep_feat_blocks = []
    pep_offsets = [0]
    edge_feat_blocks = []
    edge_pair_blocks = []
    edge_offsets = [0]

    gpcr_running = 0
    pep_running = 0
    edge_running = 0
    cursor = 0
    verified = not verify_first

    use_amp = device.type == "cuda"
    with torch.no_grad():
        for chains, chain_ids in loader:
            bs = chains.size(0)
            batch_peptides = peptide_names[cursor : cursor + bs]
            cursor += bs

            if not verified:
                pep_lens = [len(peptide_seqs[p]) for p in batch_peptides]
                _verify_token_layout(chains, chain_ids, wrapper.model, rec_len, pep_lens)
                verified = True

            chains = chains.to(device)
            chain_ids = chain_ids.to(device)
            rec_width = int((chain_ids[0] == 0).sum().item())

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = wrapper.model(
                        chains,
                        chain_ids,
                        repr_layers=[33],
                        need_head_weights=True,
                    )
            else:
                out = wrapper.model(
                    chains,
                    chain_ids,
                    repr_layers=[33],
                    need_head_weights=True,
                )

            reps_batch = out["representations"][33]
            attns_batch = out["attentions"]

            for b, peptide_name in enumerate(batch_peptides):
                pep_len = len(peptide_seqs[peptide_name])
                key = pair_key(receptor_name, peptide_name)
                if key in contacts:
                    r_side, p_side = contacts[key]
                else:
                    r_side = np.zeros((0,), dtype=np.int32)
                    p_side = np.zeros((0,), dtype=np.int32)

                g_feats, g_idx, p_feats, e_feats, e_pairs = _slice_pair_from_batch(
                    reps_batch[b],
                    attns_batch[b],
                    rec_width,
                    rec_len,
                    pep_len,
                    r_side,
                    p_side,
                )

                gpcr_feat_blocks.append(g_feats)
                gpcr_idx_blocks.append(g_idx)
                gpcr_running += len(g_idx)
                gpcr_offsets.append(gpcr_running)

                pep_feat_blocks.append(p_feats)
                pep_running += len(p_feats)
                pep_offsets.append(pep_running)

                edge_feat_blocks.append(e_feats)
                edge_pair_blocks.append(e_pairs)
                edge_running += len(e_pairs)
                edge_offsets.append(edge_running)

    gpcr_node_features = (
        np.concatenate(gpcr_feat_blocks, axis=0)
        if gpcr_running > 0
        else np.zeros((0, NODE_DIM), dtype=np.float16)
    )
    gpcr_node_indices = (
        np.concatenate(gpcr_idx_blocks, axis=0)
        if gpcr_running > 0
        else np.zeros((0,), dtype=np.int32)
    )
    pep_node_features = (
        np.concatenate(pep_feat_blocks, axis=0)
        if pep_running > 0
        else np.zeros((0, NODE_DIM), dtype=np.float16)
    )
    edge_features = (
        np.concatenate(edge_feat_blocks, axis=0)
        if edge_running > 0
        else np.zeros((0, EDGE_DIM), dtype=np.float16)
    )
    edge_pairs = (
        np.concatenate(edge_pair_blocks, axis=0)
        if edge_running > 0
        else np.zeros((0, 2), dtype=np.int32)
    )

    return (
        gpcr_node_features,
        gpcr_node_indices,
        np.array(gpcr_offsets, dtype=np.int64),
        pep_node_features,
        np.array(pep_offsets, dtype=np.int64),
        edge_features,
        edge_pairs,
        np.array(edge_offsets, dtype=np.int64),
    )


def main():
    root = Path(project_root())
    parser = argparse.ArgumentParser(
        description="Extract MINT per-residue + cross-attention graph features"
    )
    parser.add_argument(
        "--contacts",
        required=True,
        help="folder holding DeorphaNN Arpeggio parquet files",
    )
    parser.add_argument(
        "--out",
        default=str(root / "embeddings" / "mint_graph_features.h5"),
        help="output HDF5 cache path",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stop after this many receptors (0 = all)",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(root / "Data" / "c_elegans_preprocessed.pkl", "rb") as handle:
        data = pickle.load(handle)

    pairs = data["pairs"]
    gpcr_seqs = data["gpcr_seqs"]
    peptide_seqs = data["peptide_seqs"]

    contacts, total_edges, dropped = load_contacts(
        os.path.expanduser(args.contacts), gpcr_seqs, peptide_seqs
    )
    if dropped > 0:
        raise RuntimeError(f"Arpeggio conversion dropped {dropped} out-of-range edges")
    print(f"loaded {len(contacts)} contact pairs ({total_edges} edges)")

    mint_root, checkpoint, config_path = resolve_mint_paths(root)
    if not mint_root.is_dir():
        raise FileNotFoundError(f"MINT repo not found at {mint_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MINT checkpoint not found at {checkpoint}")
    if not config_path.is_file():
        raise FileNotFoundError(f"MINT config not found at {config_path}")

    CollateFn, MINTWrapper, load_config = import_mint(mint_root)
    cfg = load_config(str(config_path))
    device = torch.device(args.device or pick_device())
    print(f"device: {device}")

    wrapper = MINTWrapper(
        cfg, str(checkpoint), sep_chains=True, device=str(device), use_multimer=True
    )
    wrapper.eval()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = finished_receptors(args.out)
    receptors = sorted(pairs["GPCR name"].unique())
    todo = [r for r in receptors if r not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"receptors total={len(receptors)}  done={len(done)}  todo={len(todo)}")

    for idx, receptor_name in enumerate(tqdm(todo, desc="MINT graph features")):
        pep_names = sorted(
            pairs.loc[pairs["GPCR name"] == receptor_name, "Peptide"].unique()
        )
        (
            g_feats,
            g_idx,
            g_off,
            p_feats,
            p_off,
            e_feats,
            e_pairs,
            e_off,
        ) = extract_receptor(
            wrapper=wrapper,
            CollateFn=CollateFn,
            receptor_name=receptor_name,
            receptor_seq=gpcr_seqs[receptor_name],
            peptide_names=pep_names,
            peptide_seqs=peptide_seqs,
            contacts=contacts,
            device=device,
            batch_size=args.batch_size,
            verify_first=(idx == 0),
        )
        write_receptor(
            output_path=args.out,
            receptor_name=receptor_name,
            kept_peptides=pep_names,
            gpcr_node_features=g_feats,
            gpcr_node_indices=g_idx,
            gpcr_node_offsets=g_off,
            pep_node_features=p_feats,
            pep_node_offsets=p_off,
            edge_features=e_feats,
            edge_pairs=e_pairs,
            edge_offsets=e_off,
        )

    print(f"Done. Cache written to {args.out}")


if __name__ == "__main__":
    main()

