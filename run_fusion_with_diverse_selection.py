#!/usr/bin/env python3
"""
Compare standard batch entropy AL vs diversity-aware batch entropy AL
for Chemprop + RDKit with GNN retraining each AL round.

Comparison arms:
1) Entropy:
   - acquire `batch_size` points at once per AL round using entropy
2) Entropy-Diverse:
   - greedily acquire high-entropy points
   - after selecting a point, suppress nearby candidates in PCA space
   - encourages the batch to spread across distinct chemical regions

Surrogate: GP + PCA
Representation: Chemprop + RDKit
Metrics: R2_test, Spearman_test

Example:
python compare_entropy_vs_diverse_entropy_chemprop_rdkit.py \
  --repeats 10 --seed 42 \
  --init_train_size 200 --iteration 15 --batch_size 50 \
  --epochs 50 --gnn_batch_size 50 \
  --diversity_radius_quantile 0.10 \
  --custom_trainval /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv \
  --custom_test /work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv \
  --out_dir /work/pi_annagreen_umass_edu/nelson/ALBench/plots/entropy_vs_diverse_entropy_chemprop_rdkit
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from scipy.spatial.distance import cdist

from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score

# ---- your repo imports ----
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN_on_round


# =========================================================
# Acquisition
# =========================================================
def acquisition_entropy(std, unlabeled_idx, batch_size):
    std = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std**2)
    order = np.argsort(-entropy)
    return [unlabeled_idx[i] for i in order[:batch_size]]


def estimate_diversity_radius(X_unl_pca, quantile=0.10):
    """
    Estimate a local radius from the unlabeled pool based on each point's
    nearest-neighbor distance. Using a lower quantile makes suppression local;
    higher quantile makes it more aggressive.
    """
    n = X_unl_pca.shape[0]
    if n <= 1:
        return 0.0

    D = cdist(X_unl_pca, X_unl_pca, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    nn_dist = D.min(axis=1)

    radius = float(np.quantile(nn_dist, quantile))
    if not np.isfinite(radius):
        radius = 0.0
    return radius


def acquisition_entropy_diverse(
    std,
    unlabeled_idx,
    X_unl_pca,
    batch_size,
    diversity_radius=None,
    diversity_radius_quantile=0.10,
):
    """
    Diversity-aware entropy acquisition.

    Greedy procedure:
      1) rank candidates by entropy
      2) pick highest-entropy available point
      3) suppress all remaining candidates within a chosen radius
      4) continue until batch is full

    This keeps selections high-uncertainty while avoiding many points
    from the same local region of PCA space.
    """
    n = len(unlabeled_idx)
    if n == 0:
        return []

    std = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std**2)
    order = np.argsort(-entropy)

    if diversity_radius is None:
        diversity_radius = estimate_diversity_radius(
            X_unl_pca,
            quantile=diversity_radius_quantile
        )

    # If radius is effectively zero, this collapses to plain entropy
    if diversity_radius <= 0:
        return [unlabeled_idx[i] for i in order[:batch_size]]

    selected_local = []
    blocked = np.zeros(n, dtype=bool)

    for idx_local in order:
        if blocked[idx_local]:
            continue

        selected_local.append(idx_local)
        if len(selected_local) >= batch_size:
            break

        # Suppress nearby points around the selected point
        d = np.linalg.norm(X_unl_pca - X_unl_pca[idx_local], axis=1)
        blocked |= (d <= diversity_radius)

        # But do not block already selected bookkeeping
        for s in selected_local:
            blocked[s] = True

    # Fallback: if suppression was too aggressive, fill remaining by entropy
    if len(selected_local) < batch_size:
        already = set(selected_local)
        for idx_local in order:
            if idx_local not in already:
                selected_local.append(idx_local)
                already.add(idx_local)
            if len(selected_local) >= batch_size:
                break

    return [unlabeled_idx[i] for i in selected_local[:batch_size]]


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
# Evaluate one AL state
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
    """
    Retrain GNN on current labeled set, extract fused features,
    fit GP on labeled pool, evaluate on test, and return pool objects.
    """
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
# Standard batch entropy AL
# =========================================================
def run_batch_entropy_gp_gnn_retrain(
    train_list_org, val_list_org, test_list_org,
    model_save_dir: Path,
    seed,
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

        X_unl = fit_out["X_pool"][unlabeled_idx]
        X_unl_pca = fit_out["pca"].transform(X_unl)
        _, std = fit_out["gp"].predict(X_unl_pca, return_std=True)

        new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# =========================================================
# Diversity-aware batch entropy AL
# =========================================================
def run_batch_entropy_diverse_gp_gnn_retrain(
    train_list_org, val_list_org, test_list_org,
    model_save_dir: Path,
    seed,
    sec_repr="rdkit",
    GNN="Chemprop",
    epochs=50,
    gnn_batch_size=50,
    n_initial=200,
    n_iterations=15,
    n_batch=50,
    diversity_radius=None,
    diversity_radius_quantile=0.10,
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

        X_unl = fit_out["X_pool"][unlabeled_idx]
        X_unl_pca = fit_out["pca"].transform(X_unl)
        _, std = fit_out["gp"].predict(X_unl_pca, return_std=True)

        new_idx = acquisition_entropy_diverse(
            std=std,
            unlabeled_idx=unlabeled_idx,
            X_unl_pca=X_unl_pca,
            batch_size=n_batch,
            diversity_radius=diversity_radius,
            diversity_radius_quantile=diversity_radius_quantile,
        )

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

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
def plot_comparison(mode_to_agg, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax = axes[0]
    for mode, agg in mode_to_agg.items():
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
    ax.set_title("Entropy vs diversity-aware entropy (Chemprop + RDKit)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for mode, agg in mode_to_agg.items():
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
    ax.set_title("Entropy vs diversity-aware entropy (Chemprop + RDKit)")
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

    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--init_train_size", type=int, default=200)
    parser.add_argument("--iteration", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=50)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--gnn_batch_size", type=int, default=50)

    parser.add_argument(
        "--diversity_radius",
        type=float,
        default=None,
        help="Optional fixed suppression radius in PCA space. If omitted, estimated each round."
    )
    parser.add_argument(
        "--diversity_radius_quantile",
        type=float,
        default=0.10,
        help="Quantile of nearest-neighbor distances used to estimate the suppression radius."
    )

    parser.add_argument("--custom_trainval", type=str, required=True)
    parser.add_argument("--custom_test", type=str, required=True)

    parser.add_argument(
        "--out_dir",
        type=str,
        default="./entropy_vs_diverse_entropy_chemprop_rdkit"
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Build once with rdkit as secondary representation source
    # ---------------------------------------------------------
    builder = MoleculeDatasetBuilder(
        repr_1="rdkit",
        repr_2=None,
        custom_trainval=args.custom_trainval,
        custom_test=args.custom_test,
    )
    trainval_set, test_set = builder.build()

    mode_to_agg = {}
    all_mode_results = {}

    for mode in ["Entropy", "Entropy-Diverse"]:
        print(f"\n==============================")
        print(f"MODE: {mode}")
        print(f"==============================")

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

            run_dir = out_dir / "model_cache" / mode.replace("-", "_") / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            if mode == "Entropy":
                hist = run_batch_entropy_gp_gnn_retrain(
                    train_list_org=train_list_org,
                    val_list_org=val_list_org,
                    test_list_org=test_list_org,
                    model_save_dir=run_dir,
                    seed=seed,
                    sec_repr="rdkit",
                    GNN="Chemprop",
                    epochs=args.epochs,
                    gnn_batch_size=args.gnn_batch_size,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size,
                )
            else:
                hist = run_batch_entropy_diverse_gp_gnn_retrain(
                    train_list_org=train_list_org,
                    val_list_org=val_list_org,
                    test_list_org=test_list_org,
                    model_save_dir=run_dir,
                    seed=seed,
                    sec_repr="rdkit",
                    GNN="Chemprop",
                    epochs=args.epochs,
                    gnn_batch_size=args.gnn_batch_size,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size,
                    diversity_radius=args.diversity_radius,
                    diversity_radius_quantile=args.diversity_radius_quantile,
                )

            all_histories.append(hist)
            all_run_records.append({
                "repeat": r,
                "seed": seed,
                "mode": mode,
                "representation": "Chemprop+RDKit",
                "acq": mode,
                "surrogate": "gp",
                "results": hist,
            })

            last = hist[-1]
            print(
                f"  repeat {r+1}/{args.repeats} done | "
                f"n_labeled={last['n_labeled']} | "
                f"R2={last['R2_test']:.3f}, Spearman={last['Spearman_test']:.3f}"
            )

        json_path = out_dir / f"results_{mode.replace('-', '_')}.json"
        with open(json_path, "w") as f:
            json.dump(all_run_records, f, indent=2)

        _, agg_df = aggregate_histories(all_histories)
        mode_to_agg[mode] = agg_df
        all_mode_results[mode] = all_run_records

    # plot
    plot_path = out_dir / "entropy_vs_diverse_entropy_chemprop_rdkit.png"
    plot_comparison(mode_to_agg, plot_path)

    # summary csv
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