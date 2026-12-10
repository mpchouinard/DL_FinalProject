# Joint MINT embeddings for receptor+peptide pilot pairs.
#
#     python -m src.mint_pairs          # builds Data/mint_pilot_pairs.csv
#     pip install -e third_party/mint   # once, on a CUDA machine
#     python -m src.embed_mint
#
# Env: MINT_ROOT (default third_party/mint), MINT_CHECKPOINT (default models/mint.ckpt)

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.mint_pairs import pair_key, project_root


class PairSequenceDataset(Dataset):
    def __init__(self, dataframe):
        self.receptor = dataframe["receptor_sequence"].tolist()
        self.peptide = dataframe["peptide_sequence"].tolist()
        self.gpcr_names = dataframe["GPCR name"].tolist()
        self.peptide_names = dataframe["Peptide"].tolist()
        self.binds = dataframe["binds"].to_numpy()

    def __len__(self):
        return len(self.receptor)

    def __getitem__(self, index):
        return self.receptor[index], self.peptide[index]


def resolve_mint_paths(root):
    mint_root = Path(os.environ.get("MINT_ROOT", root / "third_party" / "mint"))
    checkpoint = Path(os.environ.get("MINT_CHECKPOINT", root / "models" / "mint.ckpt"))
    config = mint_root / "data" / "esm2_t33_650M_UR50D.json"
    return mint_root, checkpoint, config


def import_mint(mint_root):
    mint_root = str(mint_root.resolve())
    if mint_root not in sys.path:
        sys.path.insert(0, mint_root)
    from mint.helpers.extract import CollateFn, MINTWrapper, load_config

    return CollateFn, MINTWrapper, load_config


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def embed_pilot_pairs(
    csv_path,
    out_path,
    batch_size=2,
    truncation=None,
    force=False,
    device=None,
):
    root = project_root()
    mint_root, checkpoint, config_path = resolve_mint_paths(Path(root))

    if out_path.exists() and not force:
        print(f"output exists, skipping (use --force): {out_path}")
        return

    if not mint_root.is_dir():
        raise FileNotFoundError(
            f"MINT repo not found at {mint_root}. "
            "Clone https://github.com/VarunUllanat/mint into third_party/mint"
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"MINT checkpoint not found at {checkpoint}. "
            "Download from https://huggingface.co/varunullanat2012/mint/resolve/main/mint.ckpt"
        )
    if not config_path.is_file():
        raise FileNotFoundError(f"MINT config not found: {config_path}")

    CollateFn, MINTWrapper, load_config = import_mint(mint_root)
    cfg = load_config(str(config_path))
    if device is None:
        device = pick_device()
    dev = torch.device(device)

    df = pd.read_csv(csv_path)
    dataset = PairSequenceDataset(df)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=CollateFn(truncation_seq_length=truncation),
    )

    wrapper = MINTWrapper(
        cfg, str(checkpoint), sep_chains=True, device=str(dev), use_multimer=True
    )
    wrapper.eval()

    rec_batches = []
    pep_batches = []
    if truncation is not None:
        long_rec = (df["receptor_sequence"].str.len() > truncation).sum()
        long_pep = (df["peptide_sequence"].str.len() > truncation).sum()
        if long_rec or long_pep:
            print(
                f"truncation={truncation}: "
                f"{int(long_rec)} receptors and {int(long_pep)} peptides may be cropped"
            )

    with torch.no_grad():
        for chains, chain_ids in tqdm(loader, desc="MINT embed"):
            chains = chains.to(dev)
            chain_ids = chain_ids.to(dev)
            embeddings = wrapper(chains, chain_ids).float().cpu().numpy()
            rec_batches.append(embeddings[:, :1280])
            pep_batches.append(embeddings[:, 1280:])

    rec_ctx = np.concatenate(rec_batches, axis=0).astype(np.float16)
    pep_ctx = np.concatenate(pep_batches, axis=0).astype(np.float16)

    keys = np.array(
        [pair_key(g, p) for g, p in zip(df["GPCR name"], df["Peptide"])], dtype="U"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gpcr_names = np.array(df["GPCR name"].astype(str).tolist(), dtype="U")
    peptide_names = np.array(df["Peptide"].astype(str).tolist(), dtype="U")
    np.savez_compressed(
        out_path,
        keys=keys,
        gpcr_names=gpcr_names,
        peptide_names=peptide_names,
        binds=df["binds"].to_numpy(),
        rec_ctx=rec_ctx,
        pep_ctx=pep_ctx,
    )
    print(f"wrote {out_path}  shape rec={rec_ctx.shape} pep={pep_ctx.shape}")


def main():
    root = Path(project_root())
    parser = argparse.ArgumentParser(description="MINT joint embedding pilot")
    parser.add_argument(
        "--csv",
        type=Path,
        default=root / "Data" / "mint_pilot_pairs.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "embeddings" / "mint_pilot_pairs.npz",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--truncation",
        type=int,
        default=None,
        help="Per-chain max tokens (None = full length; use 512 if OOM)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    embed_pilot_pairs(
        args.csv,
        args.out,
        batch_size=args.batch_size,
        truncation=args.truncation,
        force=args.force,
        device=args.device,
    )


if __name__ == "__main__":
    main()