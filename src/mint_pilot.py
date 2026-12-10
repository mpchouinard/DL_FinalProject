# Fold-0 ESM pooled vs MINT contextualized pooled comparison.
#
#     python -m src.mint_pilot

import json
import pickle
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.cached_encoder import CachedEncoder
from src.mint_encoder import MintPairEncoder
from src.mint_pairs import filter_fold_to_pilot, project_root
from src.pooled_model import PooledESMModel
from src.train_pooled import DEFAULT_CONFIG, evaluate, train_one_fold


def _json_metrics(metrics):
    out = {k: v for k, v in metrics.items() if k != "receptor_ap"}
    out["receptor_ap"] = {k: float(v) for k, v in metrics["receptor_ap"].items()}
    for key, val in list(out.items()):
        if isinstance(val, (np.floating, np.integer)):
            out[key] = float(val)
    return out


def run_pilot(
    fold_id=0,
    seed=0,
    mint_npz=None,
    pickle_path=None,
    checkpoint_dir=None,
):
    root = Path(project_root())
    mint_npz = Path(mint_npz or root / "embeddings" / "mint_pilot_pairs.npz")
    pickle_path = Path(pickle_path or root / "Data" / "c_elegans_preprocessed.pkl")
    checkpoint_dir = Path(checkpoint_dir or root / "checkpoints" / "mint_pilot")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if not mint_npz.is_file():
        raise FileNotFoundError(
            f"Missing {mint_npz}. Run: python -m src.mint_pairs && python -m src.embed_mint"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    mint_encoder = MintPairEncoder(str(mint_npz), device=device)
    keys = list(mint_encoder.keys)
    fold = filter_fold_to_pilot(deepcopy(data["folds"][fold_id]), keys)
    print(
        f"fold {fold_id} pilot rows: "
        f"train={len(fold['train'])} test={len(fold['test'])} "
        f"(mint cache {len(keys)} pairs)"
    )

    config = dict(DEFAULT_CONFIG)
    config["model_factory"] = lambda: PooledESMModel(dropout=0.5)

    results = {}

    esm_encoder = CachedEncoder("650M", device=device)
    print("\n=== baseline: separate ESM-2 + PooledESMModel ===")
    esm_model, esm_weights, esm_val = train_one_fold(
        fold, config, esm_encoder, device, seed=seed, fold_id=fold_id
    )
    esm_test = evaluate(esm_model, esm_encoder, fold["test"])
    print(
        f"  test mAP {esm_test['map']:.4f}  AUPRC {esm_test['auprc']:.4f}  "
        f"AUROC {esm_test['auroc']:.4f}"
    )
    torch.save(esm_weights, checkpoint_dir / "fold0_esm_pooled.pt")
    results["esm_pooled"] = {
        "val": _json_metrics(esm_val),
        "test": _json_metrics(esm_test),
    }

    print("\n=== MINT joint embeddings + PooledESMModel ===")
    mint_model, mint_weights, mint_val = train_one_fold(
        fold, config, mint_encoder, device, seed=seed, fold_id=fold_id
    )
    mint_test = evaluate(mint_model, mint_encoder, fold["test"])
    print(
        f"  test mAP {mint_test['map']:.4f}  AUPRC {mint_test['auprc']:.4f}  "
        f"AUROC {mint_test['auroc']:.4f}"
    )
    torch.save(mint_weights, checkpoint_dir / "fold0_mint_pooled.pt")
    results["mint_pooled"] = {
        "val": _json_metrics(mint_val),
        "test": _json_metrics(mint_test),
    }

    metrics_path = checkpoint_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fold_id": fold_id,
                "seed": seed,
                "mint_npz": str(mint_npz),
                "n_mint_pairs": len(keys),
                **results,
            },
            f,
            indent=2,
        )
    print(f"\nwrote {metrics_path}")
    return results


def main():
    run_pilot()


if __name__ == "__main__":
    main()