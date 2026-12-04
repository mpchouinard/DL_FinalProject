# Makes MINT embeddings for every receptor and peptide pair.
# MINT is a protein language model trained on 96 million protein pairs.
# It reads both chains at once, so the embedding already carries the
# cross chain information that ESM-2 cannot see. ESM-2 reads each chain
# on its own, which is why our head had to learn the interaction from
# only 457 positives.
#
# This writes one row per pair, so it is 65 x 339 = 22035 forward passes.
# That is a lot more work than src/embed.py. Run it on a GPU node.
# The job saves partial results, so a job that runs out of time can pick
# up where it stopped. Just run it again.
#
# Nothing here edits the CSVs.
#
# Set these first:
#     export MINT_REPO=/path/to/mint
#     export MINT_CKPT=/path/to/mint.ckpt
#
# Run it with:
#     python -m src.embed_mint
#
# Smoke test on a few pairs first:
#     python -m src.embed_mint --limit 8

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

# MINT crops anything longer than this. Our longest pair is 573 tokens,
# so 640 keeps every pair whole. The README example uses 512, which would
# cut off 6 receptors and 2093 pairs. Do not drop this below 576.
CROP_LENGTH = 640

# Pairs per forward pass. Drop this if the GPU runs out of memory.
BATCH_SIZE = 16

# Save partial results this often so a killed job is not wasted.
SAVE_EVERY = 2000

# Same CSVs that src/embed.py reads.
SOURCES = {
    "receptors": ("C. Elegans GPCR.csv", "GPCR name", "GPCR sequence"),
    "peptides": ("C. Elegans Peptides.csv", "Peptide name", "Peptide sequence"),
}

# MINT ships this config inside its own repo.
CONFIG_RELATIVE = "data/esm2_t33_650M_UR50D.json"


# Root dir of repo
def project_root():
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(here))


# Pulls a name to sequence dict out of one CSV.
# Same reader as src/embed.py so the two caches line up.
def read_sequence_csv(csv_path, name_column, sequence_column):
    table = pd.read_csv(csv_path)
    sequences = {}

    for row_number in range(len(table)):
        name = table[name_column].iloc[row_number]
        sequence = table[sequence_column].iloc[row_number]

        # Blank rows come back as NaN
        if not isinstance(name, str):
            continue
        if not isinstance(sequence, str):
            continue

        sequences[name] = sequence

    return sequences


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


# Reads the two env vars we need and complains clearly if they are missing.
def read_paths():
    repo = os.environ.get("MINT_REPO")
    checkpoint = os.environ.get("MINT_CKPT")

    if repo is None:
        print("MINT_REPO is not set. Point it at your clone of the mint repo.")
        sys.exit(1)
    if checkpoint is None:
        print("MINT_CKPT is not set. Point it at mint.ckpt.")
        sys.exit(1)

    config_path = os.path.join(repo, CONFIG_RELATIVE)
    if not os.path.exists(config_path):
        print("Cannot find " + config_path)
        print("Check that MINT_REPO really points at the mint repo root.")
        sys.exit(1)
    if not os.path.exists(checkpoint):
        print("Cannot find " + checkpoint)
        sys.exit(1)

    return repo, checkpoint, config_path


# Builds every receptor and peptide combination in a fixed order.
# Receptor major, so index = receptor_number * peptide_count + peptide_number.
# Returns the two name lists and a dataframe MINT can read.
def build_pairs(receptors, peptides):
    receptor_names = sorted(receptors.keys())
    peptide_names = sorted(peptides.keys())

    rows = []
    for receptor_name in receptor_names:
        for peptide_name in peptide_names:
            rows.append({
                "GPCR name": receptor_name,
                "Peptide": peptide_name,
                "receptor_seq": receptors[receptor_name],
                "peptide_seq": peptides[peptide_name],
            })

    return receptor_names, peptide_names, pd.DataFrame(rows)


# Digs the hidden size out of MINT's config.
# load_config may hand back an object or a plain dict, so try both.
def embed_width(config):
    if hasattr(config, "encoder_embed_dim"):
        return int(config.encoder_embed_dim)
    if isinstance(config, dict) and "encoder_embed_dim" in config:
        return int(config["encoder_embed_dim"])

    # The config file we ship against says 1280. Fall back to that.
    print("  could not read encoder_embed_dim, assuming 1280")
    return 1280


# Loads whatever a previous run already finished.
# Returns the array and how many rows are filled in.
def load_partial(partial_path, total, width):
    if not os.path.exists(partial_path):
        return np.zeros((total, width), dtype=np.float16), 0

    saved = np.load(partial_path, allow_pickle=False)
    done = int(saved["done"])
    stored = saved["embeddings"]

    # Shape changed, so the old partial is useless. Start over.
    if stored.shape[0] != total or stored.shape[1] != width:
        print("  partial file does not match, starting over")
        return np.zeros((total, width), dtype=np.float16), 0

    print("  resuming, " + str(done) + " / " + str(total) + " already done")
    return stored, done


def save_partial(partial_path, embeddings, done):
    np.savez(partial_path, embeddings=embeddings, done=np.int64(done))


# Runs MINT over every pair and gives back one vector per pair.
# sep_chains=True keeps the two chains separate, so the result is the
# receptor half and the peptide half stuck together. The MINT authors
# say that works better than the averaged version.
def embed_pairs(pairs, repo, checkpoint, config_path, device, partial_path, limit):
    # MINT is imported from its own clone, not from our repo.
    sys.path.insert(0, repo)
    from mint.helpers.extract import load_config, CSVDataset, CollateFn, MINTWrapper

    total = len(pairs)
    if limit is not None and limit < total:
        total = limit
        pairs = pairs.iloc[:total]

    # MINT reads its sequences from a CSV, so write one out for it.
    input_path = os.path.join(os.path.dirname(partial_path), "mint_input.csv")
    pairs.to_csv(input_path, index=False)

    config = load_config(config_path)
    wrapper = MINTWrapper(config, checkpoint, sep_chains=True, device=device)

    # sep_chains doubles the width, one block per chain.
    width = 2 * embed_width(config)

    embeddings, done = load_partial(partial_path, total, width)
    if done >= total:
        print("  nothing left to do")
        return embeddings

    dataset = CSVDataset(input_path, "receptor_seq", "peptide_seq")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        collate_fn=CollateFn(CROP_LENGTH),
        shuffle=False,
    )

    position = 0
    since_save = 0

    for batch in loader:
        chains = batch[0]
        chain_ids = batch[1]
        size = chains.shape[0]

        # Skip ahead over whatever the last run already finished.
        if position + size <= done:
            position = position + size
            continue

        chains = chains.to(device)
        chain_ids = chain_ids.to(device)

        with torch.no_grad():
            output = wrapper(chains, chain_ids)

        block = output.to(torch.float32).cpu().numpy().astype(np.float16)
        embeddings[position:position + size, :] = block

        position = position + size
        since_save = since_save + size

        if since_save >= SAVE_EVERY:
            save_partial(partial_path, embeddings, position)
            since_save = 0
            print("    " + str(position) + " / " + str(total), flush=True)

        if position >= total:
            break

    save_partial(partial_path, embeddings, position)
    print("    " + str(position) + " / " + str(total), flush=True)
    return embeddings


# Loads the finished cache back for training.
# pair_index maps "receptor_name|peptide_name" to a row number.
def load_pair_embeddings(npz_path):
    loaded = np.load(npz_path, allow_pickle=False)
    receptor_names = loaded["receptor_names"].tolist()
    peptide_names = loaded["peptide_names"].tolist()

    pair_index = {}
    row = 0
    for receptor_name in receptor_names:
        for peptide_name in peptide_names:
            pair_index[receptor_name + "|" + peptide_name] = row
            row = row + 1

    return {
        "receptor_names": receptor_names,
        "peptide_names": peptide_names,
        "pair_index": pair_index,
        "embeddings": loaded["embeddings"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="only do this many pairs, for a smoke test")
    args = parser.parse_args()

    root = project_root()
    data_folder = os.path.join(root, "Data")
    out_folder = os.path.join(root, "embeddings")
    os.makedirs(out_folder, exist_ok=True)

    repo, checkpoint, config_path = read_paths()
    device = pick_device()
    print("device: " + device)
    print("mint repo: " + repo)

    if device == "cpu":
        print("")
        print("WARNING: no GPU found. This is 22035 forward passes through a")
        print("650M model. Do not run the full job on a CPU.")
        print("")

    receptor_file = SOURCES["receptors"]
    peptide_file = SOURCES["peptides"]

    receptors = read_sequence_csv(
        os.path.join(data_folder, receptor_file[0]), receptor_file[1], receptor_file[2])
    peptides = read_sequence_csv(
        os.path.join(data_folder, peptide_file[0]), peptide_file[1], peptide_file[2])

    receptor_names, peptide_names, pairs = build_pairs(receptors, peptides)
    print(str(len(receptor_names)) + " receptors x " + str(len(peptide_names))
          + " peptides = " + str(len(pairs)) + " pairs")

    if args.limit is None:
        out_path = os.path.join(out_folder, "pairs_mint.npz")
    else:
        out_path = os.path.join(out_folder, "pairs_mint_smoke.npz")

    if os.path.exists(out_path):
        print("already cached at " + out_path + ", nothing to do")
        return

    partial_path = os.path.join(out_folder, "pairs_mint.partial.npz")
    embeddings = embed_pairs(pairs, repo, checkpoint, config_path, device,
                             partial_path, args.limit)

    # A smoke test only fills the first few rows, so do not claim it is
    # the real cache. Keep the names so the row order stays readable.
    np.savez_compressed(
        out_path,
        receptor_names=np.array(receptor_names),
        peptide_names=np.array(peptide_names),
        embeddings=embeddings,
    )
    print("wrote " + out_path + "  " + str(embeddings.shape))

    if args.limit is None and os.path.exists(partial_path):
        os.remove(partial_path)


if __name__ == "__main__":
    main()
