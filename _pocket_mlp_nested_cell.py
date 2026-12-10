import optuna

# Reuses Nested Optuna v2 globals when present; otherwise define them here.
if "TOTAL_TRIALS" not in globals():
    SEED = 0
    HPO_SEEDS = (0, 1, 2)
    ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)
    TOTAL_TRIALS = 40
    FIXED_PATIENCE = 5
    LOSS_FNS = {"bce": bce_loss, "focal": focal_loss}


def receptor_ap_columns(receptor_ap):
    return {f"ap_{name}": value for name, value in sorted(receptor_ap.items())}


POCKET_MLP_KIND = "pocket_mlp"
POCKET_MLP_RUN = "pocket_mlp_nested_v2"
POCKET_MLP_SEED = 34


def suggest_params_pocket_mlp(trial):
    return {
        "loss": trial.suggest_categorical("loss", ["bce", "focal"]),
        "dropout": trial.suggest_categorical("dropout", [0.1, 0.3, 0.5]),
        "lr": trial.suggest_float("lr", 3e-5, 3e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.01, 0.1, log=True),
        "negatives": trial.suggest_categorical("negatives", [4, 10]),
        "use_product": trial.suggest_categorical("use_product", [False, True]),
        "mask": trial.suggest_categorical("mask", ["pocket", "ecl_or_pocket"]),
    }


def model_factory_pocket_mlp(params):
    dropout = params["dropout"]
    use_product = bool(params["use_product"])
    mask_field = params["mask"]
    return lambda d=dropout, p=use_product, m=mask_field: PooledESMModel(
        dropout=d,
        use_pocket_mask=True,
        use_product=p,
        mask_field=m,
    )


def build_config_pocket_mlp(params):
    return {
        "model_factory": model_factory_pocket_mlp(params),
        "lr": params["lr"],
        "weight_decay": params["weight_decay"],
        "negatives_per_agonist": params["negatives"],
        "loss_fn": LOSS_FNS[params["loss"]],
        "batch_size": 32,
        "epochs": 30,
        "patience": FIXED_PATIENCE,
        "select_by": "map",
        "grad_clip": 1.0,
    }


def make_objective_pocket_mlp(fold):
    def objective(trial):
        config = build_config_pocket_mlp(suggest_params_pocket_mlp(trial))
        maps = []
        for seed in HPO_SEEDS:
            _, _, val = train_one_fold(fold, config, encoder, seed=seed, train_key="train")
            maps.append(float(val["map"]))
            gc.collect()
            torch.cuda.empty_cache()
        trial.set_user_attr("seed_maps", maps)
        return float(np.mean(maps))
    return objective


out_folder = Path("checkpoints") / "nested_v2"
out_folder.mkdir(parents=True, exist_ok=True)
metrics_path = out_folder / "metrics.csv"
if metrics_path.exists():
    nested_rows = pd.read_csv(metrics_path).to_dict("records")
else:
    nested_rows = []
done = {(row["method"], int(row["fold"])) for row in nested_rows}

checkpoint_folder = Path("checkpoints") / POCKET_MLP_RUN
checkpoint_folder.mkdir(parents=True, exist_ok=True)

for fold_id, fold in enumerate(folds):
    study_name = f"{POCKET_MLP_KIND}_v2_fold{fold_id}"
    print(f"\n=== {POCKET_MLP_KIND} fold {fold_id}  test {fold['test_families']}  hpt {fold['hpt_families']} ===")
    if (POCKET_MLP_KIND, fold_id) in done:
        print("  already in metrics.csv; skip")
        continue

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage="sqlite:///optuna_study.db",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED + fold_id + POCKET_MLP_SEED),
    )
    n_done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, TOTAL_TRIALS - n_done)
    if remaining == 0:
        print(f"  HPO already complete ({n_done}/{TOTAL_TRIALS})")
    else:
        print(f"  HPO {n_done}/{TOTAL_TRIALS}, running {remaining} more")
        study.optimize(make_objective_pocket_mlp(fold), n_trials=remaining, show_progress_bar=True)

    print(f"  best mean val mAP: {study.best_value:.4f}")
    print(f"  best params: {study.best_params}")

    config = build_config_pocket_mlp(study.best_params)
    seed_maps = []
    seed_scores = []
    last_val = None
    for seed in ENSEMBLE_SEEDS:
        model, weights, val = train_one_fold(
            fold, config, encoder, seed=seed, fold_id=fold_id, train_key="train_full"
        )
        scores = predict_scores(model, encoder, fold["test"])
        seed_metrics = metrics_from_scores(fold["test"], scores)
        seed_maps.append(float(seed_metrics["map"]))
        seed_scores.append(scores)
        last_val = val
        torch.save(weights, checkpoint_folder / f"fold{fold_id}_seed{seed}.pt")
        print(
            f"  seed {seed}  val mAP {val['map']:.4f}  "
            f"test mAP {seed_metrics['map']:.4f}  top5 {seed_metrics['top5']:.4f}"
        )
        del model, weights
        gc.collect()
        torch.cuda.empty_cache()

    ensemble_scores = np.mean(np.stack(seed_scores, axis=0), axis=0)
    test = metrics_from_scores(fold["test"], ensemble_scores)
    print(
        f"  -> ensemble test mAP {test['map']:.4f} "
        f"(mean seed {np.mean(seed_maps):.4f} ± {np.std(seed_maps):.4f}, "
        f"random {test['random_map']:.4f})"
    )
    row = {
        "method": POCKET_MLP_KIND,
        "fold": fold_id,
        "hpo_val_map": study.best_value,
        "val_map": last_val["map"],
        "test_map": test["map"],
        "test_map_seed_mean": float(np.mean(seed_maps)),
        "test_map_seed_std": float(np.std(seed_maps)),
        "test_random_map": test["random_map"],
        "test_auprc": test["auprc"],
        "test_auroc": test["auroc"],
        "test_agonists": test["n_agonists"],
        "test_top5": test["top5"],
        "test_top17": test["top17"],
        "test_top20": test["top20"],
        **{f"test_map_seed{seed}": m for seed, m in zip(ENSEMBLE_SEEDS, seed_maps)},
        **study.best_params,
        **receptor_ap_columns(test["receptor_ap"]),
    }
    nested_rows.append(row)
    pd.DataFrame(nested_rows).to_csv(metrics_path, index=False)
    gc.collect()
    torch.cuda.empty_cache()

nested_results = pd.DataFrame(nested_rows)
compare_methods = ["pooled", "pocket", POCKET_MLP_KIND]
subset = nested_results[nested_results["method"].isin(compare_methods)]
print("\n=== per-fold ensemble test (pooled vs pocket attention vs pocket MLP) ===")
print(subset[[
    "method", "fold", "hpo_val_map", "test_map", "test_map_seed_mean",
    "test_random_map", "test_top5", "test_top17", "test_top20",
]].sort_values(["fold", "method"]).to_string(index=False))

print("\n=== mean ensemble test mAP (ablation) ===")
for kind in compare_methods:
    group = nested_results[nested_results["method"] == kind]
    if group.empty:
        print(f"{kind:12s}  (no rows yet)")
        continue
    print(
        f"{kind:12s}  ensemble {group['test_map'].mean():.4f} ± {group['test_map'].std():.4f}   "
        f"seed-mean {group['test_map_seed_mean'].mean():.4f} ± {group['test_map_seed_mean'].std():.4f}"
    )

pocket_mlp = nested_results.loc[nested_results["method"] == POCKET_MLP_KIND]
pocket_attn = nested_results.loc[nested_results["method"] == "pocket"]
if not pocket_mlp.empty and not pocket_attn.empty:
    paired = pocket_mlp.set_index("fold")[["test_map"]].join(
        pocket_attn.set_index("fold")[["test_map"]],
        lsuffix="_mlp", rsuffix="_attn", how="inner",
    )
    paired["delta_mlp_minus_attn"] = paired["test_map_mlp"] - paired["test_map_attn"]
    print("\n=== pocket MLP vs pocket attention (per-fold test mAP) ===")
    print(paired.to_string())
    print(f"mean delta (MLP - attention): {paired['delta_mlp_minus_attn'].mean():.4f}")