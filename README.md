# GPCR Agonist Prediction with ESM-2

CS/DS 541 final project. 
Projectmates:
Nathan Fass, 
Marc Godbout-Chouinard, 
Andrey Sargsyan,
Joseph DiPietro

## Setup


pip install -r requirements.txt
python -m src.data.dataset

Use to run data. Once loaded, it is cached, and shouldnt be loaded again.

## ESM-2 embeddings (per chain)

```bash
python -m src.embed
```

Writes `embeddings/receptors_650M.npz` and `embeddings/peptides_650M.npz`.

## MINT joint embedding pilot

[MINT](https://github.com/VarunUllanat/mint) embeds receptor and peptide **together**
(cross-chain attention). Vectors are cached **per pair**, not per protein.

### Setup (GPU machine — e.g. WPI Turing)

1. Clone MINT if `third_party/mint` is missing:
   `git clone https://github.com/VarunUllanat/mint.git third_party/mint`
2. Install MINT in editable mode: `pip install -e third_party/mint`  
   If that clashes with project PyTorch, use MINT’s `conda env create -f third_party/mint/environment.yml`
   only to run `embed_mint`, then train in the main venv with the resulting `.npz`.
3. Download the checkpoint (~2.5 GB):
   ```bash
   mkdir -p models
   curl -L -o models/mint.ckpt \
     https://huggingface.co/varunullanat2012/mint/resolve/main/mint.ckpt
   ```
   Or set `MINT_CHECKPOINT` to your path.
4. Optional env vars: `MINT_ROOT` (default `third_party/mint`), `MINT_CHECKPOINT` (default `models/mint.ckpt`).

### Commands

```bash
python -m src.mint_pairs      # Data/mint_pilot_pairs.csv (~900 pairs)
python -m src.embed_mint      # embeddings/mint_pilot_pairs.npz (use --truncation 512 if OOM)
jupyter notebook MintPilot.ipynb   # or: python -m src.mint_pilot
```

Training compares fold 0 **pooled ESM** vs **MINT contextualized pooled** and writes
`checkpoints/mint_pilot/metrics.json`.

### Turing Slurm (commit the script, then submit)

Yes — commit [`scripts/mint_pilot_gpu.sh`](scripts/mint_pilot_gpu.sh). You do **not** run the
Python steps by hand on the login node; you only queue the script:

```bash
ssh <user>@turing.wpi.edu
cd ~/DL_FinalProject
git pull
# one-time: venv, pip install -r requirements.txt, download models/mint.ckpt (see above)
mkdir -p logs

# CS 541: account cs541 + partition academic (NOT your email, NOT short alone)
sacctmgr show associations user=$USER format=Account,Partition,QOS -p
sbatch scripts/mint_pilot_gpu.sh
# or explicitly:
# sbatch --account=cs541 --partition=academic scripts/mint_pilot_gpu.sh
```

You can disconnect after `sbatch`. Check progress with `squeue -u $USER` and
`tail -f logs/mint_pilot_<jobid>.out`.

**`Invalid account or account/partition combination`:** Match **account + partition**
([Turing FAQ #10](https://docs.turing.wpi.edu/help/faq/)). For CS 541:
`--account=cs541` with `--partition=academic`. The QOS column (`long,quick,short`)
is not the partition name. Do not use `nsfass@wpi.edu` as `--account`.

Interactive alternative: `sjupyter` or Open OnDemand — see
[`CrossAttentionTraining.ipynb`](CrossAttentionTraining.ipynb).

## Files

All of this lands in `data/`.

`labels.csv` - raw label table 

`receptors.fasta` - 65 receptor sequences 

`peptides.fasta` - 339 peptide sequences 

`pairs.csv` - labels joined to sequences 

`pdb/` - the 403 downloaded PDB files 

## Dataset

`Pairs` - 22035

`Receptors` - 65

`Peptides` - 339

`Agonists` - 457, or 2.07 percent

`Imbalance` - 47.2 to 1

`Receptor length` - 321 to 536, mean 416

`Peptide length` - 3 to 37, mean 12

Every receptor was tested against every peptide. 65 x 339 = 22035.

Most agonists sit on 7 receptors. DMSR-7-1 alone has 61. Watch this when
splitting, or one fold takes nearly all the positives.

## Why the download is small

The HuggingFace repo is 77.7 GB. Most of it is AlphaFold output we skip.

`pair_representations` - 64.3 GB, skipped

`relaxed_PDBs` - 11.5 GB, we take 403 of 22035 files

`DeorphaNN_training` - 1.8 GB, we take the label CSV only

`DeorphaNN_scores` - 966 KB, not yet, needed later for the baseline

The repo has no FASTA file. Sequences only live inside the PDB files, receptor
as chain A and peptide as chain B.

Since every receptor was tested against every peptide, one receptor folder
holds all 339 peptides. One file from each other receptor gives the remaining
64 receptors. So we need 403 files, not 22035.

## Layout

```
src/data/download.py   fetch the label CSV and the PDB subset
src/data/dataset.py    parse PDBs, join sequences, write pairs.csv
```

## Status

Done: raw data import.

Not done: EDA, preprocessing and splits, ESM-2 embeddings, model.

This code loads sequences, not embeddings. Turning the 404 sequences into
per-residue tensors is a separate GPU step.
