#!/usr/bin/env python3
"""
Fusion-level Active Learning experiment WITH gnn_train_round behavior (GNN retrained each AL round).

Representation levels compared:
1) RDKit                               (no GNN retrain; GP+entropy on RDKit)
2) Chemprop + RDKit                    (GNN retrained each round; sec_repr="rdkit")
3) Chemprop + RDKit + ECFP (small)     (GNN retrained each round; sec_repr="rdkit_ecfp")
4) Chemprop + RDKit + MolFormer        (GNN retrained each round; sec_repr="rdkit_trf")

Acquisition: entropy ONLY
Surrogate: GP ONLY
Metrics (test set only): R2_test, Spearman_test
Plot: mean±std across repeats vs AL round for both metrics.

This script uses *your* implementations:
- MoleculeDatasetBuilder / split_train_val / compute_ecfp (data_tools/dataset.py)
- build_pyg_dataset (utils/GNN_utils.py)
- run_GNN_on_round (model/GNN_pipeline.py)  <-- this is the gnn_train_round behavior

Run example:
python run_fusion_levels_entropy_gnnretrain.py \
  --repeats 10 --seed 42 \
  --init_train_size 200 --iteration 15 --batch_size 50 \
  --ecfp_bits 512 \
  --epochs 50 --gnn_batch_size 50 \
  --custom_trainval /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv \
  --custom_test /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv \
  --out_dir /work/pi_annagreen_umass_edu/nelson/ALBench/plots/fusion_levels_entropy_gnnretrain
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score

# ---- your repo imports ----
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val, compute_ecfp
from utils.helpers import set_seed, get_Xy
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN_on_round


# =========================================================
# Acquisition: entropy only
# =========================================================
def acquisition_entropy(std, unlabeled_idx, batch_size):
    std = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std**2)
    order = np.argsort(-entropy)
    return [unlabeled_idx[i] for i in order[:batch_size]]


# =========================================================
# GP surrogate with PCA (same spirit as your AL_pipeline.py)
# =========================================================
def train_gp_with_pca(X_train, y_train, X_val, n_components=50, random_state=42):
    pca = PCA(n_components=min(n_components, X_train.shape[1]), random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)

    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=3,
        random_state=random_state,
        alpha=1e-3,
    )
    gp.fit(X_train_pca, y_train)
    return gp, pca


# =========================================================
# RDKit-only AL (no GNN retrain)
# =========================================================
def run_al_entropy_gp_fixed_repr(
    X_pool, y_pool,
    X_val, y_val,
    X_test, y_test,
    seed,
    n_initial=200,
    n_iterations=15,
    n_batch=50,
):
    rng = np.random.RandomState(seed)
    init_idx = rng.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    history = []

    for it in range(n_iterations):
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        gp, pca = train_gp_with_pca(
            X_train=X_train_al,
            y_train=y_train_al,
            X_val=X_val,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
        )

        X_test_pca = pca.transform(X_test)
        y_pred_test = gp.predict(X_test_pca)

        r2 = float(r2_score(y_test, y_pred_test))
        rho, _ = spearmanr(y_test, y_pred_test)
        sp = float(rho) if rho is not None else float("nan")

        history.append({
            "round": it + 1,
            "n_labeled": int(len(labeled_idx)),
            "R2_test": r2,
            "Spearman_test": sp,
        })

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca.transform(X_unl)
        _, std = gp.predict(X_unl_pca, return_std=True)

        new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# =========================================================
# GNN retrain each round (gnn_train_round behavior)
# =========================================================
def run_al_entropy_gp_gnn_retrain(
    train_list_org, val_list_org, test_list_org,
    model_save_dir: Path,
    seed,
    sec_repr=None,
    GNN="Chemprop",
    epochs=50,
    gnn_batch_size=50,
    n_initial=200,
    n_iterations=15,
    n_batch=50,
):
    """
    Mirrors your run_GNN_active_learning behavior, but:
    - strategy fixed to 'entropy'
    - surrogate fixed to GP
    - records ONLY R2_test and Spearman_test
    """
    rng = np.random.RandomState(seed)
    init_idx = rng.choice(len(train_list_org), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list_org)) if i not in labeled_idx]

    history = []

    model_save_dir.mkdir(parents=True, exist_ok=True)

    for it in range(n_iterations):
        # retrain GNN on current labeled set and re-extract representations
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
            train_list_org=train_list_org,
            val_list_org=val_list_org,
            test_list_org=test_list_org,
            labeled_idx=labeled_idx,
            save_dir=str(model_save_dir),
            GNN=GNN,
            epochs=epochs,
            batch_size=gnn_batch_size,
            seed=seed,
            sec_repr=sec_repr,
        )

        # train GP surrogate on labeled representations
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        gp, pca = train_gp_with_pca(
            X_train=X_train_al,
            y_train=y_train_al,
            X_val=X_val,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
        )

        # evaluate on test
        X_test_pca = pca.transform(X_test)
        y_pred_test = gp.predict(X_test_pca)

        r2 = float(r2_score(y_test, y_pred_test))
        rho, _ = spearmanr(y_test, y_pred_test)
        sp = float(rho) if rho is not None else float("nan")

        history.append({
            "round": it + 1,
            "n_labeled": int(len(labeled_idx)),
            "R2_test": r2,
            "Spearman_test": sp,
        })

        # acquire next batch by entropy on unlabeled pool
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca.transform(X_unl)
        _, std = gp.predict(X_unl_pca, return_std=True)

        new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# =========================================================
# Representation utilities (for sec_repr keys)
# =========================================================
def add_ecfp_to_samples(samples, n_bits):
    for item in samples:
        arr = compute_ecfp(item["smiles"], n_bits=n_bits)
        if arr is None:
            raise ValueError(f"ECFP failed for SMILES: {item['smiles']}")
        item["ecfp"] = arr.astype(np.float32)


def add_concat_key(samples, out_key, keys):
    for item in samples:
        vecs = []
        for k in keys:
            if k not in item:
                raise KeyError(f"Missing key '{k}' in sample dict. Keys: {list(item.keys())}")
            vecs.append(item[k])
        item[out_key] = np.concatenate(vecs, axis=0).astype(np.float32)


# =========================================================
# Aggregation + plotting
# =========================================================
def aggregate_histories(histories):
    rows = []
    for rep_i, hist in enumerate(histories):
        for d in hist:
            rows.append({
                "repeat": rep_i,
                "round": d["round"],
                "n_labeled": d["n_labeled"],
                "R2_test": d["R2_test"],
                "Spearman_test": d["Spearman_test"],
            })
    df = pd.DataFrame(rows)
    agg = (df.groupby("round")
             .agg(
                 n_labeled_mean=("n_labeled", "mean"),
                 R2_mean=("R2_test", "mean"),
                 R2_std=("R2_test", "std"),
                 Sp_mean=("Spearman_test", "mean"),
                 Sp_std=("Spearman_test", "std"),
             )
             .reset_index())
    return df, agg


def plot_levels(level_to_agg, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax = axes[0]
    for level, agg in level_to_agg.items():
        ax.errorbar(
            agg["round"].values,
            agg["R2_mean"].values,
            yerr=agg["R2_std"].values,
            marker="o", linewidth=2, capsize=3, label=level
        )
    ax.set_xlabel("AL round")
    ax.set_ylabel("Test R²")
    ax.set_title("Test R² vs AL round (mean ± std)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for level, agg in level_to_agg.items():
        ax.errorbar(
            agg["round"].values,
            agg["Sp_mean"].values,
            yerr=agg["Sp_std"].values,
            marker="o", linewidth=2, capsize=3, label=level
        )
    ax.set_xlabel("AL round")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_title("Test Spearman vs AL round (mean ± std)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--init_train_size", type=int, default=200)
    parser.add_argument("--iteration", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=50)

    parser.add_argument("--ecfp_bits", type=int, default=512,
                        help="Small ECFP length for ~1558 samples (default 512).")

    parser.add_argument("--epochs", type=int, default=50,
                        help="GNN epochs per AL round (gnn_train_round behavior).")
    parser.add_argument("--gnn_batch_size", type=int, default=50,
                        help="PyG DataLoader batch size for GNN training/inference.")

    parser.add_argument("--custom_trainval", type=str, required=True)
    parser.add_argument("--custom_test", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./fusion_levels_entropy_gnnretrain")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Build datasets ONCE with RDKit + MolFormer using YOUR builder
    # (this uses your molformer implementation/checkpoint/pooling)
    # ---------------------------------------------------------
    builder = MoleculeDatasetBuilder(
        repr_1="rdkit",
        repr_2="molformer",              # <-- molformer, as you clarified
        custom_trainval=args.custom_trainval,
        custom_test=args.custom_test,
    )
    trainval_set, test_set = builder.build()

    # ECFP small + concat keys needed for sec_repr
    add_ecfp_to_samples(trainval_set, n_bits=args.ecfp_bits)
    add_ecfp_to_samples(test_set, n_bits=args.ecfp_bits)

    add_concat_key(trainval_set, out_key="rdkit_ecfp", keys=["rdkit", "ecfp"])
    add_concat_key(test_set, out_key="rdkit_ecfp", keys=["rdkit", "ecfp"])

    add_concat_key(trainval_set, out_key="rdkit_trf", keys=["rdkit", "molformer"])
    add_concat_key(test_set, out_key="rdkit_trf", keys=["rdkit", "molformer"])

    # Levels:
    levels = [
        ("RDKit", {"kind": "fixed"}),
        ("Chemprop+RDKit", {"kind": "gnn_retrain", "sec_repr": "rdkit"}),
        ("Chemprop+RDKit+ECFP", {"kind": "gnn_retrain", "sec_repr": "rdkit_ecfp"}),
        ("Chemprop+RDKit+MolFormer", {"kind": "gnn_retrain", "sec_repr": "rdkit_trf"}),
    ]

    level_to_agg = {}

    for level_name, cfg in levels:
        print(f"\n==============================")
        print(f"LEVEL: {level_name}")
        print(f"==============================")

        all_histories = []
        all_run_records = []

        for r in range(args.repeats):
            seed = args.seed + r
            set_seed(seed)

            # split train/val from trainval_set
            train_set, val_set = split_train_val(
                trainval_set,
                split="scaffold",
                val_ratio=0.2,
                seed=seed,
            )

            if cfg["kind"] == "fixed":
                # RDKit only
                X_pool, y_pool, _ = get_Xy(train_set, "rdkit", return_smiles=True)
                X_val, y_val = get_Xy(val_set, "rdkit")
                X_test, y_test = get_Xy(test_set, "rdkit")

                hist = run_al_entropy_gp_fixed_repr(
                    X_pool=X_pool, y_pool=y_pool,
                    X_val=X_val, y_val=y_val,
                    X_test=X_test, y_test=y_test,
                    seed=seed,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size,
                )

            elif cfg["kind"] == "gnn_retrain":
                sec_repr = cfg["sec_repr"]

                # Build PyG datasets with sec_repr for fusion
                train_list_org = build_pyg_dataset(train_set, sec_repr=sec_repr)
                val_list_org = build_pyg_dataset(val_set, sec_repr=sec_repr)
                test_list_org = build_pyg_dataset(test_set, sec_repr=sec_repr)

                gnn_dir = out_dir / "gnn_retrain_cache" / f"{level_name.replace('+','_')}_seed{seed}"
                gnn_dir.mkdir(parents=True, exist_ok=True)

                hist = run_al_entropy_gp_gnn_retrain(
                    train_list_org=train_list_org,
                    val_list_org=val_list_org,
                    test_list_org=test_list_org,
                    model_save_dir=gnn_dir,
                    seed=seed,
                    sec_repr=sec_repr,
                    GNN="Chemprop",
                    epochs=args.epochs,
                    gnn_batch_size=args.gnn_batch_size,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size,
                )

            else:
                raise ValueError(f"Unknown kind: {cfg['kind']}")

            all_histories.append(hist)
            all_run_records.append({
                "repeat": r,
                "seed": seed,
                "level": level_name,
                "acq": "entropy",
                "surrogate": "gp",
                "gnn_train_round": (cfg["kind"] == "gnn_retrain"),
                "sec_repr": cfg.get("sec_repr", None),
                "results": hist,
            })

            print(f"  repeat {r+1}/{args.repeats} done | last round: "
                  f"R2={hist[-1]['R2_test']:.3f}, Spearman={hist[-1]['Spearman_test']:.3f}")

        # save per-level json
        level_json = out_dir / f"results_{level_name.replace('+','_')}.json"
        with open(level_json, "w") as f:
            json.dump(all_run_records, f, indent=2)

        # aggregate
        _, agg_df = aggregate_histories(all_histories)
        level_to_agg[level_name] = agg_df

    # plot
    plot_path = out_dir / "fusion_levels_entropy_gnnretrain_test_R2_Spearman.png"
    plot_levels(level_to_agg, plot_path)

    # summary csv
    summary_rows = []
    for level, agg in level_to_agg.items():
        last = agg.iloc[-1]
        summary_rows.append({
            "level": level,
            "last_round": int(last["round"]),
            "n_labeled_mean": float(last["n_labeled_mean"]),
            "R2_mean": float(last["R2_mean"]),
            "R2_std": float(last["R2_std"]) if not np.isnan(last["R2_std"]) else 0.0,
            "Spearman_mean": float(last["Sp_mean"]),
            "Spearman_std": float(last["Sp_std"]) if not np.isnan(last["Sp_std"]) else 0.0,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "summary_last_round.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nDONE.")
    print(f"- Plot: {plot_path}")
    print(f"- Summary CSV: {summary_csv}")
    print(f"- JSONs saved in: {out_dir}")
    print(f"- GNN retrain each round used for: Chemprop fusion levels")
    print(f"- MolFormer computed via your MoleculeDatasetBuilder(repr_2='molformer')")


if __name__ == "__main__":
    main()