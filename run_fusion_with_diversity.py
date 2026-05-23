#!/usr/bin/env python3
"""
Minimal next experiment:
Compare batch vs sequential acquisition for BOTH entropy and diversity
using Chemprop + RDKit with GNN retraining each AL step/round.

Arms:
1) Batch-Entropy
2) Sequential-Entropy
3) Batch-Diversity
4) Sequential-Diversity

Common setup:
- Same train/val split per repeat
- Same initial labeled set per repeat
- Chemprop + RDKit
- GP surrogate on fused representation
- GNN retrained each acquisition step/round
- Metrics recorded only at common n_labeled checkpoints:
    init_train_size, init_train_size + batch_size, ..., init_train_size + (iteration-1)*batch_size

Suggested first run:
--repeats 1 --iteration 5 --batch_size 50

Example:
python compare_batch_sequential_entropy_diversity_chemprop_rdkit.py \
  --repeats 1 --seed 42 \
  --init_train_size 200 --iteration 5 --batch_size 50 \
  --epochs 50 --gnn_batch_size 50 \
  --custom_trainval /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv \
  --custom_test /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv \
  --out_dir /work/pi_annagreen_umass_edu/nelson/ALBench/plots/entropy_diversity_batch_vs_seq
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
from data_tools.dataset import MoleculeDatasetBuilder
from data_tools.dataset import split_train_val
from utils.helpers import set_seed
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN_on_round


# =========================================================
# GP surrogate with PCA
# =========================================================
def train_gp_with_pca(X_train, y_train, n_components=50, random_state=42):
    ncomp = min(n_components, X_train.shape[1], X_train.shape[0])
    pca = PCA(n_components=ncomp, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)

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
# Acquisition functions
# =========================================================
def acquisition_entropy(std, unlabeled_idx, batch_size):
    std = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std**2)
    order = np.argsort(-entropy)
    return [unlabeled_idx[i] for i in order[:batch_size]]


def _binary_to_float_matrix(X):
    """
    Tries to ensure matrix is 0/1 float for Tanimoto-like similarity.
    Assumes RDKit descriptor block may be non-binary, but ECFP/fingerprint-style
    inputs are often 0/1. Since sec_repr='rdkit' here, diversity is computed
    in the fused Chemprop+RDKit space returned by run_GNN_on_round.
    We use cosine-like binary/Tanimoto-inspired overlap after thresholding >0.
    """
    return (np.asarray(X) > 0).astype(np.float32)


def tanimoto_similarity_matrix(A, B):
    """
    A: (nA, d) binary
    B: (nB, d) binary
    returns: (nA, nB)
    """
    inter = A @ B.T
    A_sum = A.sum(axis=1, keepdims=True)
    B_sum = B.sum(axis=1, keepdims=True).T
    union = A_sum + B_sum - inter
    sim = inter / np.maximum(union, 1e-9)
    return sim


def acquisition_diversity(X_pool, labeled_idx, unlabeled_idx, batch_size):
    """
    Model-agnostic diversity:
    choose points with LOWEST max similarity to current labeled set.
    This is a greedy dissimilarity-to-labeled acquisition.

    Uses a Tanimoto-style similarity on thresholded features.
    """
    if len(unlabeled_idx) == 0:
        return []

    X_bin = _binary_to_float_matrix(X_pool)

    labeled_bin = X_bin[labeled_idx]
    unlabeled_bin = X_bin[unlabeled_idx]

    sim_to_labeled = tanimoto_similarity_matrix(unlabeled_bin, labeled_bin)
    max_sim = sim_to_labeled.max(axis=1)
    diversity_score = 1.0 - max_sim

    order = np.argsort(-diversity_score)
    return [unlabeled_idx[i] for i in order[:batch_size]]


# =========================================================
# Fit/evaluate one AL state
# =========================================================
def fit_and_evaluate_state(
    train_list_org,
    val_list_org,
    test_list_org,
    labeled_idx,
    model_save_dir,
    seed,
    step_tag,
    sec_repr="rdkit",
    GNN="Chemprop",
    epochs=50,
    gnn_batch_size=50,
):
    step_dir = model_save_dir / f"step_{step_tag}"
    step_dir.mkdir(parents=True, exist_ok=True)

    X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
        train_list_org=train_list_org,
        val_list_org=val_list_org,
        test_list_org=test_list_org,
        labeled_idx=labeled_idx,
        save_dir=str(step_dir),
        GNN=GNN,
        epochs=epochs,
        batch_size=gnn_batch_size,
        seed=seed,
        sec_repr=sec_repr,
    )

    X_train_al = X_pool[labeled_idx]
    y_train_al = y_pool[labeled_idx]

    gp, pca = train_gp_with_pca(
        X_train=X_train_al,
        y_train=y_train_al,
        n_components=min(50, X_train_al.shape[1]),
        random_state=seed + int(step_tag) if str(step_tag).isdigit() else seed,
    )

    X_test_pca = pca.transform(X_test)
    y_pred_test = gp.predict(X_test_pca)

    r2 = float(r2_score(y_test, y_pred_test))
    rho, _ = spearmanr(y_test, y_pred_test)
    sp = float(rho) if rho is not None else float("nan")

    return {
        "X_pool": X_pool,
        "y_pool": y_pool,
        "gp": gp,
        "pca": pca,
        "R2_test": r2,
        "Spearman_test": sp,
    }


# =========================================================
# Generic batch runner
# =========================================================
def run_batch_mode(
    train_list_org,
    val_list_org,
    test_list_org,
    model_save_dir: Path,
    seed,
    strategy,
    sec_repr="rdkit",
    GNN="Chemprop",
    epochs=50,
    gnn_batch_size=50,
    n_initial=200,
    n_iterations=15,
    n_batch=50,
):
    rng = np.random.RandomState(seed)
    init_idx = rng.choice(len(train_list_org), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list_org)) if i not in labeled_idx]

    history = []

    for it in range(n_iterations):
        fit_out = fit_and_evaluate_state(
            train_list_org=train_list_org,
            val_list_org=val_list_org,
            test_list_org=test_list_org,
            labeled_idx=labeled_idx,
            model_save_dir=model_save_dir,
            seed=seed,
            step_tag=it,
            sec_repr=sec_repr,
            GNN=GNN,
            epochs=epochs,
            gnn_batch_size=gnn_batch_size,
        )

        history.append({
            "round": it + 1,
            "mode_round": it + 1,
            "n_labeled": int(len(labeled_idx)),
            "R2_test": fit_out["R2_test"],
            "Spearman_test": fit_out["Spearman_test"],
        })

        if len(unlabeled_idx) == 0:
            break

        if strategy == "entropy":
            X_unl = fit_out["X_pool"][unlabeled_idx]
            X_unl_pca = fit_out["pca"].transform(X_unl)
            _, std = fit_out["gp"].predict(X_unl_pca, return_std=True)
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)

        elif strategy == "diversity":
            new_idx = acquisition_diversity(
                X_pool=fit_out["X_pool"],
                labeled_idx=labeled_idx,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# =========================================================
# Generic sequential runner
# =========================================================
def run_sequential_mode(
    train_list_org,
    val_list_org,
    test_list_org,
    model_save_dir: Path,
    seed,
    checkpoint_sizes,
    strategy,
    sec_repr="rdkit",
    GNN="Chemprop",
    epochs=50,
    gnn_batch_size=50,
    n_initial=200,
):
    checkpoint_sizes = sorted(checkpoint_sizes)

    rng = np.random.RandomState(seed)
    init_idx = rng.choice(len(train_list_org), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list_org)) if i not in labeled_idx]

    history = []
    max_target = max(checkpoint_sizes)

    sequential_step = 0

    while len(labeled_idx) <= max_target:
        fit_out = fit_and_evaluate_state(
            train_list_org=train_list_org,
            val_list_org=val_list_org,
            test_list_org=test_list_org,
            labeled_idx=labeled_idx,
            model_save_dir=model_save_dir,
            seed=seed,
            step_tag=sequential_step,
            sec_repr=sec_repr,
            GNN=GNN,
            epochs=epochs,
            gnn_batch_size=gnn_batch_size,
        )

        if len(labeled_idx) in checkpoint_sizes:
            history.append({
                "round": len(history) + 1,
                "mode_round": sequential_step + 1,
                "n_labeled": int(len(labeled_idx)),
                "R2_test": fit_out["R2_test"],
                "Spearman_test": fit_out["Spearman_test"],
            })

        if len(labeled_idx) == max_target or len(unlabeled_idx) == 0:
            break

        if strategy == "entropy":
            X_unl = fit_out["X_pool"][unlabeled_idx]
            X_unl_pca = fit_out["pca"].transform(X_unl)
            _, std = fit_out["gp"].predict(X_unl_pca, return_std=True)
            new_idx = acquisition_entropy(std, unlabeled_idx, 1)

        elif strategy == "diversity":
            new_idx = acquisition_diversity(
                X_pool=fit_out["X_pool"],
                labeled_idx=labeled_idx,
                unlabeled_idx=unlabeled_idx,
                batch_size=1,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]
        sequential_step += 1

    return history


# =========================================================
# Aggregation
# =========================================================
def aggregate_histories(histories):
    rows = []
    for rep_i, hist in enumerate(histories):
        for d in hist:
            rows.append({
                "repeat": rep_i,
                "round": d["round"],
                "mode_round": d["mode_round"],
                "n_labeled": d["n_labeled"],
                "R2_test": d["R2_test"],
                "Spearman_test": d["Spearman_test"],
            })

    df = pd.DataFrame(rows)

    agg = (
        df.groupby(["round", "n_labeled"], as_index=False)
          .agg(
              mode_round_mean=("mode_round", "mean"),
              R2_mean=("R2_test", "mean"),
              R2_std=("R2_test", "std"),
              Sp_mean=("Spearman_test", "mean"),
              Sp_std=("Spearman_test", "std"),
          )
          .sort_values("n_labeled")
          .reset_index(drop=True)
    )
    return df, agg


# =========================================================
# Plotting
# =========================================================
def plot_four_way(mode_to_agg, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=150)

    order = [
        "Batch-Entropy",
        "Sequential-Entropy",
        "Batch-Diversity",
        "Sequential-Diversity",
    ]

    ax = axes[0]
    for mode in order:
        agg = mode_to_agg[mode]
        ax.errorbar(
            agg["n_labeled"].values,
            agg["R2_mean"].values,
            yerr=agg["R2_std"].fillna(0).values,
            marker="o",
            linewidth=2,
            capsize=3,
            label=mode,
        )
    ax.set_xlabel("Number of labeled compounds")
    ax.set_ylabel("Test R²")
    ax.set_title("Batch vs Sequential | Entropy vs Diversity")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for mode in order:
        agg = mode_to_agg[mode]
        ax.errorbar(
            agg["n_labeled"].values,
            agg["Sp_mean"].values,
            yerr=agg["Sp_std"].fillna(0).values,
            marker="o",
            linewidth=2,
            capsize=3,
            label=mode,
        )
    ax.set_xlabel("Number of labeled compounds")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_title("Batch vs Sequential | Entropy vs Diversity")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--init_train_size", type=int, default=200)
    parser.add_argument("--iteration", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=50)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--gnn_batch_size", type=int, default=50)

    parser.add_argument("--custom_trainval", type=str, required=True)
    parser.add_argument("--custom_test", type=str, required=True)

    parser.add_argument(
        "--out_dir",
        type=str,
        default="./entropy_diversity_batch_vs_seq"
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    builder = MoleculeDatasetBuilder(
        repr_1="rdkit",
        repr_2=None,
        custom_trainval=args.custom_trainval,
        custom_test=args.custom_test,
    )
    trainval_set, test_set = builder.build()

    checkpoint_sizes = [
        args.init_train_size + i * args.batch_size
        for i in range(args.iteration)
    ]

    modes = [
        ("Batch-Entropy", "batch", "entropy"),
        ("Sequential-Entropy", "sequential", "entropy"),
        ("Batch-Diversity", "batch", "diversity"),
        ("Sequential-Diversity", "sequential", "diversity"),
    ]

    mode_to_agg = {}

    for mode_name, mode_kind, strategy in modes:
        print("\n==============================")
        print(f"MODE: {mode_name}")
        print("==============================")

        all_histories = []
        all_run_records = []

        for r in range(args.repeats):
            seed = args.seed + r
            set_seed(seed)

            train_set, val_set = split_train_val(
                trainval_set,
                split="scaffold",
                val_ratio=0.2,
                seed=seed,
            )

            train_list_org = build_pyg_dataset(train_set, sec_repr="rdkit")
            val_list_org = build_pyg_dataset(val_set, sec_repr="rdkit")
            test_list_org = build_pyg_dataset(test_set, sec_repr="rdkit")

            run_dir = out_dir / "model_cache" / mode_name.replace("-", "_") / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            if mode_kind == "batch":
                hist = run_batch_mode(
                    train_list_org=train_list_org,
                    val_list_org=val_list_org,
                    test_list_org=test_list_org,
                    model_save_dir=run_dir,
                    seed=seed,
                    strategy=strategy,
                    sec_repr="rdkit",
                    GNN="Chemprop",
                    epochs=args.epochs,
                    gnn_batch_size=args.gnn_batch_size,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size,
                )
            else:
                hist = run_sequential_mode(
                    train_list_org=train_list_org,
                    val_list_org=val_list_org,
                    test_list_org=test_list_org,
                    model_save_dir=run_dir,
                    seed=seed,
                    checkpoint_sizes=checkpoint_sizes,
                    strategy=strategy,
                    sec_repr="rdkit",
                    GNN="Chemprop",
                    epochs=args.epochs,
                    gnn_batch_size=args.gnn_batch_size,
                    n_initial=args.init_train_size,
                )

            all_histories.append(hist)
            all_run_records.append({
                "repeat": r,
                "seed": seed,
                "mode": mode_name,
                "mode_kind": mode_kind,
                "strategy": strategy,
                "representation": "Chemprop+RDKit",
                "surrogate": "gp",
                "results": hist,
            })

            last = hist[-1]
            print(
                f"  repeat {r+1}/{args.repeats} done | "
                f"n_labeled={last['n_labeled']} | "
                f"R2={last['R2_test']:.3f}, Spearman={last['Spearman_test']:.3f}"
            )

        json_path = out_dir / f"results_{mode_name.replace('-', '_')}.json"
        with open(json_path, "w") as f:
            json.dump(all_run_records, f, indent=2)

        _, agg_df = aggregate_histories(all_histories)
        mode_to_agg[mode_name] = agg_df

    plot_path = out_dir / "four_way_batch_vs_sequential_entropy_diversity.png"
    plot_four_way(mode_to_agg, plot_path)

    summary_rows = []
    for mode, agg in mode_to_agg.items():
        for _, row in agg.iterrows():
            summary_rows.append({
                "mode": mode,
                "round": int(row["round"]),
                "n_labeled": int(row["n_labeled"]),
                "R2_mean": float(row["R2_mean"]),
                "R2_std": float(0.0 if pd.isna(row["R2_std"]) else row["R2_std"]),
                "Spearman_mean": float(row["Sp_mean"]),
                "Spearman_std": float(0.0 if pd.isna(row["Sp_std"]) else row["Sp_std"]),
                "mode_round_mean": float(row["mode_round_mean"]),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "summary_all_checkpoints.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nDONE.")
    print(f"- Plot: {plot_path}")
    print(f"- Summary CSV: {summary_csv}")
    print(f"- JSONs saved in: {out_dir}")


if __name__ == "__main__":
    main()