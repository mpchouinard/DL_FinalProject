#!/bin/bash -l
module load python/3.11
cd ~/DL_FinalProject
source .venv/bin/activate
python scripts/compare_losses.py
