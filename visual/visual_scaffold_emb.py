import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score

from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed, get_Xy
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN
from data_tools.dataset import get_scaffold


def compute_scaffold_labels(smiles_series: pd.Series):
    """Return scaffold list aligned with smiles_series index."""
    return smiles_series.apply(get_scaffold).tolist()

def scaffold_frequency(scaffolds):
    return Counter(scaffolds)

def filter_scaffolds_by_min_count(scaffolds, min_count=10):
    """Return mask for samples whose scaffold count >= min_count."""
    freq = scaffold_frequency(scaffolds)
    mask = np.array([freq[s] >= min_count for s in scaffolds], dtype=bool)
    return mask, freq

def knn_scaffold_purity(X, scaffolds, k=50):
    """
    For each point, compute fraction of its k nearest neighbors (excluding itself)
    that share the same scaffold. Return mean purity.
    """
    X = np.asarray(X)
    scaffolds = np.asarray(scaffolds)

    # k+1 because the nearest neighbor is itself (distance 0)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="euclidean")
    nn.fit(X)
    neigh_idx = nn.kneighbors(X, return_distance=False)

    purities = []
    for i in range(len(X)):
        idx = neigh_idx[i]
        idx = idx[idx != i]  # drop self if present
        if len(idx) == 0:
            purities.append(0.0)
            continue
        purities.append(np.mean(scaffolds[idx] == scaffolds[i]))
    return float(np.mean(purities))

def plot_pca2d(X, scaffolds, title, max_scaffolds=10, seed=42):
    """
    PCA->2D scatter. Only color top-N most frequent scaffolds; others are gray.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X)

    pca2 = PCA(n_components=2, random_state=seed)
    Z = pca2.fit_transform(X)

    freq = scaffold_frequency(scaffolds)
    top_scafs = [s for s, _ in freq.most_common(max_scaffolds)]
    top_set = set(top_scafs)

    # assign group label
    groups = np.array([s if s in top_set else "OTHER" for s in scaffolds], dtype=object)

    plt.figure(figsize=(7, 5))
    for g in top_scafs:
        m = (groups == g)
        plt.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.7, label=g)
    m_other = (groups == "OTHER")
    if m_other.any():
        plt.scatter(Z[m_other, 0], Z[m_other, 1], s=8, alpha=0.25, label="OTHER")

    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(loc="best", fontsize=8, frameon=True)
    plt.tight_layout()
    return pca2

def plot_two_repr_pca2d(
    X1, X2, scaffolds,
    title1="Fixed representation",
    title2="GNN",
    max_scaffolds=10,
    seed=42,
):
    """
    X1, X2: [N, D] representations for the same molecules (same order!)
    scaffolds: list[str] of length N
    """

    X1 = np.asarray(X1)
    X2 = np.asarray(X2)
    scaffolds = np.asarray(scaffolds)

    # fit PCA separately (this is fine for visualization)
    Z1 = PCA(n_components=2, random_state=seed).fit_transform(X1)
    Z2 = PCA(n_components=2, random_state=seed).fit_transform(X2)

    freq = Counter(scaffolds)
    top_scafs = [s for s, _ in freq.most_common(max_scaffolds)]
    top_set = set(top_scafs)

    def draw(ax, Z, title):
        for s in top_scafs:
            m = scaffolds == s
            ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.7, label=s)
        m_other = np.array([s not in top_set for s in scaffolds])
        ax.scatter(Z[m_other, 0], Z[m_other, 1], s=8, alpha=0.2, color="gray", label="Other")

        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=False, sharey=False)

    draw(axes[0], Z1, title1)
    draw(axes[1], Z2, title2)

    # legend only once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.9])
    return fig

def plot_two_repr_pca3d(
    X1, X2, scaffolds,
    title1="Fixed representation",
    title2="GNN embedding",
    max_scaffolds=10,
    seed=42,
    elev=20,
    azim=35,
):
    """
    PCA->3D scatter for two representations in one figure (two subplots).

    X1, X2: [N, D] representations for the same molecules (same order!)
    scaffolds: list[str] length N
    """
    X1 = np.asarray(X1)
    X2 = np.asarray(X2)
    scaffolds = np.asarray(scaffolds)

    Z1 = PCA(n_components=3, random_state=seed).fit_transform(X1)
    Z2 = PCA(n_components=3, random_state=seed).fit_transform(X2)

    freq = Counter(scaffolds)
    top_scafs = [s for s, _ in freq.most_common(max_scaffolds)]
    top_set = set(top_scafs)

    def draw3d(ax, Z, title):
        # top scaffolds
        for s in top_scafs:
            m = (scaffolds == s)
            ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=10, alpha=0.7, label=s)
        # others
        m_other = np.array([s not in top_set for s in scaffolds])
        if m_other.any():
            ax.scatter(Z[m_other, 0], Z[m_other, 1], Z[m_other, 2], s=8, alpha=0.15, color="gray", label="Other")

        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        ax.view_init(elev=elev, azim=azim)

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    draw3d(ax1, Z1, title1)
    draw3d(ax2, Z2, title2)

    # legend only once (use handles from ax1)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    return fig


def evaluate_representation(X, scaffolds, rep_name, seed=0, min_scaffold_count_for_sil=10):
    """
    Print:
      - kNN scaffold purity
      - silhouette score (for sufficiently frequent scaffolds only)
    """
    print(f"\n=== Representation: {rep_name} ===")
    print("X shape:", np.asarray(X).shape)

    purity30 = knn_scaffold_purity(X, scaffolds, k=30)
    purity50 = knn_scaffold_purity(X, scaffolds, k=50)
    print(f"kNN scaffold purity @30: {purity30:.4f}")
    print(f"kNN scaffold purity @50: {purity50:.4f}")

    mask, freq = filter_scaffolds_by_min_count(scaffolds, min_count=min_scaffold_count_for_sil)
    kept = int(mask.sum())
    print(f"Silhouette eval: keeping {kept}/{len(scaffolds)} samples with scaffold count >= {min_scaffold_count_for_sil}")
    if kept >= 50:
        X_kept = np.asarray(X)[mask]
        sc_kept = np.asarray(scaffolds)[mask]
        # silhouette expects integer labels
        uniq = {s: i for i, s in enumerate(sorted(set(sc_kept)))}
        y = np.array([uniq[s] for s in sc_kept], dtype=int)
        sil = silhouette_score(X_kept, y, metric="euclidean")
        print(f"Silhouette (scaffold labels): {sil:.4f}")
    else:
        print("Silhouette skipped (not enough samples after filtering).")

def main(
    dataset_name: str,
    save_path: str,
    seed: int = 42,
    val_ratio: float = 0.2,
    repr_1: str = "rdkit",
    gnn_name: str = "Chemprop",
    gnn_epochs: int = 50,
    gnn_batch_size: int = 50,
    max_scaffolds_plot: int = 10,
    dimension_plot: int = 2,
):
    """
    Compares:
      1) fixed representation on train_set: get_Xy(train_set, "rdkit")
      2) GNN embedding on train_list: run_GNN(train_list, ...) -> X_pool
    """
    set_seed(seed)

    # ---------- Build / load fixed trainval/test split (same as your training code) ----------
    trainval_pkl = os.path.join(save_path, "trainval_set.pkl")
    test_pkl = os.path.join(save_path, "test_set.pkl")

    if dataset_name == "permeability":
        builder = MoleculeDatasetBuilder(
            repr_1=repr_1,
            repr_2=None,
            custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
            custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
        )
    else:
        builder = MoleculeDatasetBuilder(
            repr_1=repr_1,
            repr_2=None,
            split="scaffold",
            val_ratio=val_ratio,
            seed=42,  # fix test split
            molnet_name=dataset_name,
        )
    trainval_set, test_set = builder.build()
    os.makedirs(save_path, exist_ok=True)
    pickle.dump(trainval_set, open(trainval_pkl, "wb"))
    pickle.dump(test_set, open(test_pkl, "wb"))

    # repeat-specific train/val split
    train_set, val_set = split_train_val(
        trainval_set,
        split="scaffold",
        val_ratio=val_ratio,
        seed=seed,
    )

    # ---------- RDKit representation (train pool only) ----------
    X_fixed_pool, y_fixed_pool, smiles_pool = get_Xy(train_set, repr_1, return_smiles=True)
    scaffolds = compute_scaffold_labels(pd.Series(smiles_pool))

    # ---------- GNN representation (train pool only) ----------
    train_list = build_pyg_dataset(train_set)
    val_list = build_pyg_dataset(val_set)
    test_list = build_pyg_dataset(test_set)

    # run_GNN returns X_pool, y_pool, X_val, y_val, X_test, y_test
    X_gnn_pool, y_gnn_pool, _, _, _, _ = run_GNN(
        train_list, val_list, test_list,
        save_dir=save_path,
        GNN=gnn_name,
        epochs=gnn_epochs,
        batch_size=gnn_batch_size,
        seed=seed,
    )

    # ---------- Evaluate ----------
    # To make metrics comparable, optionally project both to same dimension (e.g., PCA50) first.
    # But for "scaffold separability", raw space is fine. We also provide PCA2D plots.

    evaluate_representation(X_fixed_pool, scaffolds, rep_name=f"{repr_1} representation (pool)", seed=seed)
    evaluate_representation(X_gnn_pool, scaffolds, rep_name=f"{gnn_name} embedding (pool)", seed=seed)

    # ---------- Visualize ----------
    # plot_pca2d(X_fixed_pool, scaffolds, title="RDKit: PCA2D (train pool)", max_scaffolds=max_scaffolds_plot, seed=seed)
    # plot_pca2d(X_gnn_pool, scaffolds, title=f"{gnn_name}: PCA2D (train pool)", max_scaffolds=max_scaffolds_plot, seed=seed)

    # plt.savefig(os.path.join(save_path, "scaffold_pca2d_comparison.pdf"), bbox_inches="tight")

    if dimension_plot == 2:
        fig = plot_two_repr_pca2d(
            X_fixed_pool,
            X_gnn_pool,
            scaffolds,
            title1=f"{repr_1} representation",
            title2="Chemprop embedding",
            max_scaffolds=max_scaffolds_plot,
            seed=seed,
        )
        fig.savefig(os.path.join(save_path, f"scaffold_pca2d_comparison_{repr_1}.pdf"), bbox_inches="tight")
    elif dimension_plot == 3:
        fig = plot_two_repr_pca3d(
            X_fixed_pool,
            X_gnn_pool,
            scaffolds,
            title1=f"{repr_1} representation",
            title2="Chemprop embedding",
            max_scaffolds=max_scaffolds_plot,
            seed=seed,
            elev=20,
            azim=35,
        )
        fig.savefig(os.path.join(save_path, f"scaffold_pca3d_comparison_{repr_1}.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main(
        dataset_name="ESOL",
        save_path="./results/scaffold_emb_eval",
        seed=42,
        val_ratio=0.2,
        repr_1="rdkit",
        # repr_1="molformer",
        gnn_name="Chemprop",  # or "AttentiveFP"
        gnn_epochs=50,
        gnn_batch_size=50,
        max_scaffolds_plot=10,
        dimension_plot=3,
    )
