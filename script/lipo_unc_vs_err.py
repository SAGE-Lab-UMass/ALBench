#!/usr/bin/env python3

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, root_mean_squared_error

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed, get_Xy, get_fuse_Xy
from model.AL_pipeline import train_surrogate_model
from acquisition.acq_func import (
    acquisition_random,
    acquisition_ei,
    acquisition_entropy_gaussian,
)


def safe_spearman(abs_err, std):
    rho, p = spearmanr(abs_err, std)
    if rho is None or np.isnan(rho):
        return np.nan, np.nan
    return float(rho), float(p)


def load_lipo_split(repr_1, repr_2, split_mode, seed, val_ratio):
    builder = MoleculeDatasetBuilder(
        repr_1=repr_1,
        repr_2=repr_2,
        split=split_mode,
        val_ratio=val_ratio,
        seed=42,
        molnet_name="lipo",
    )

    trainval_set, test_set = builder.build()

    train_set, val_set = split_train_val(
        trainval_set,
        split=split_mode,
        val_ratio=val_ratio,
        seed=seed,
    )

    return train_set, val_set, test_set


def load_Xy(train_set, val_set, test_set, repr_1, repr_2, save_dir=None, seed=42):
    NON_GNN = ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]
    GNN = ["Chemprop", "AttentiveFP"]

    if repr_1 in NON_GNN and repr_2 is None:
        X_pool, y_pool = get_Xy(train_set, repr_1)
        X_val, y_val = get_Xy(val_set, repr_1)
        X_test, y_test = get_Xy(test_set, repr_1)
        return X_pool, y_pool, X_val, y_val, X_test, y_test

    if repr_1 in GNN and repr_2 is None:
        if save_dir is None:
            save_dir = "./results/lipo_unc_vs_err_gnn_cache"
        os.makedirs(save_dir, exist_ok=True)

        train_list = build_pyg_dataset(train_set)
        val_list = build_pyg_dataset(val_set)
        test_list = build_pyg_dataset(test_set)

        return run_GNN(
            train_list,
            val_list,
            test_list,
            save_dir=save_dir,
            GNN=repr_1,
            epochs=50,
            batch_size=50,
            seed=seed,
        )

    if repr_1 in NON_GNN and repr_2 in NON_GNN:
        X_pool, y_pool = get_fuse_Xy(train_set, repr_1, repr_2)
        X_val, y_val = get_fuse_Xy(val_set, repr_1, repr_2)
        X_test, y_test = get_fuse_Xy(test_set, repr_1, repr_2)
        return X_pool, y_pool, X_val, y_val, X_test, y_test

    if repr_1 in GNN and repr_2 in NON_GNN:
        if save_dir is None:
            save_dir = "./results/lipo_unc_vs_err_gnn_cache"
        os.makedirs(save_dir, exist_ok=True)

        train_list = build_pyg_dataset(train_set, sec_repr=repr_2)
        val_list = build_pyg_dataset(val_set, sec_repr=repr_2)
        test_list = build_pyg_dataset(test_set, sec_repr=repr_2)

        return run_GNN(
            train_list,
            val_list,
            test_list,
            save_dir=save_dir,
            GNN=repr_1,
            epochs=50,
            batch_size=50,
            seed=seed,
            sec_repr=repr_2,
        )

    raise ValueError(f"Unsupported representation combo: {repr_1}, {repr_2}")


def run_lipo_spearman_over_time(
    X_pool,
    y_pool,
    X_val,
    y_val,
    X_test,
    y_test,
    seed,
    init_train_size=500,
    batch_size=218,
    iteration=10,
    pca_components=50,
    uq="entropy",
):
    rng = np.random.RandomState(seed)

    labeled_idx = list(rng.choice(len(X_pool), init_train_size, replace=False))
    unlabeled_idx = [i for i in range(len(X_pool)) if i not in labeled_idx]

    history = []

    for it in range(iteration + 1):
        X_train = X_pool[labeled_idx]
        y_train = y_pool[labeled_idx]

        sg_model, pca_model, _ = train_surrogate_model(
            X_train=X_train,
            X_val=X_val,
            y_train=y_train,
            y_val=y_val,
            model_type="gp",
            n_components=min(pca_components, X_train.shape[1]),
            random_state=seed + it,
        )

        X_val_pca = pca_model.transform(X_val)
        X_test_pca = pca_model.transform(X_test)

        val_mu, val_std = sg_model.predict(X_val_pca, return_std=True)
        test_mu, test_std = sg_model.predict(X_test_pca, return_std=True)

        val_abs_err = np.abs(y_val - val_mu)
        test_abs_err = np.abs(y_test - test_mu)

        val_rho, val_p = safe_spearman(val_abs_err, val_std)
        test_rho, test_p = safe_spearman(test_abs_err, test_std)

        rmse_val = root_mean_squared_error(y_val, val_mu)
        rmse_test = root_mean_squared_error(y_test, test_mu)
        r2_val = r2_score(y_val, val_mu)
        r2_test = r2_score(y_test, test_mu)

        rec = {
            "iteration": it,
            "n_labeled": len(labeled_idx),
            "val_spearman": val_rho,
            "val_p": val_p,
            "test_spearman": test_rho,
            "test_p": test_p,
            "RMSE_val": rmse_val,
            "RMSE_test": rmse_test,
            "R2_val": r2_val,
            "R2_test": r2_test,
        }

        history.append(rec)

        print(
            f"iter={it:02d} n={len(labeled_idx):4d} | "
            f"VAL rho={val_rho:.4f}, TEST rho={test_rho:.4f} | "
            f"R2_test={r2_test:.4f}, RMSE_test={rmse_test:.4f}",
            flush=True,
        )

        if it == iteration or len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)

        mean, std = sg_model.predict(X_unl_pca, return_std=True)

        n_select = min(batch_size, len(unlabeled_idx))

        if uq == "random":
            new_idx = acquisition_random(unlabeled_idx, n_select)

        elif uq == "entropy":
            new_idx = acquisition_entropy_gaussian(std, unlabeled_idx, n_select)

        elif uq == "ei":
            y_best = np.min(y_train)
            new_idx = acquisition_ei(
                mean,
                std,
                y_best,
                unlabeled_idx,
                n_select,
                xi=0.01,
            )

        else:
            raise ValueError(f"Unsupported uq: {uq}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in set(new_idx)]

    return history


def plot_history(history, out_path, title):
    n_labeled = [h["n_labeled"] for h in history]
    val_rho = [h["val_spearman"] for h in history]

    plt.figure(figsize=(8, 5))

    # ONLY validation line
    plt.plot(n_labeled, val_rho, marker="o")

    plt.axhline(0.0, linestyle="--", linewidth=1)

    plt.xlabel("Number of labeled compounds")
    plt.ylabel("Spearman corr(|error|, GP std)")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="lipo")
    parser.add_argument("--repr_1", type=str, default="rdkit")
    parser.add_argument("--repr_2", type=str, default=None)
    parser.add_argument("--split_mode", type=str, default="scaffold", choices=["scaffold", "random"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)

    parser.add_argument("--init_train_size", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=218)
    parser.add_argument("--iteration", type=int, default=10)

    parser.add_argument("--pca_components", type=int, default=50)
    parser.add_argument("--uq", type=str, default="entropy", choices=["random", "entropy", "ei"])

    parser.add_argument("--out_dir", type=str, default="./results/lipo_gp_spearman_over_time")

    args = parser.parse_args()

    if args.dataset != "lipo":
        raise ValueError("This script is configured for --dataset lipo.")

    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label = args.repr_1 if args.repr_2 is None else f"{args.repr_1}+{args.repr_2}"
    safe_label = label.replace("+", "_plus_")

    train_set, val_set, test_set = load_lipo_split(
        repr_1=args.repr_1,
        repr_2=args.repr_2,
        split_mode=args.split_mode,
        seed=args.seed,
        val_ratio=args.val_ratio,
    )

    print(f"Dataset: lipo")
    print(f"Representation: {label}")
    print(f"Split mode: {args.split_mode}")
    print(f"train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")

    X_pool, y_pool, X_val, y_val, X_test, y_test = load_Xy(
        train_set,
        val_set,
        test_set,
        args.repr_1,
        args.repr_2,
    )

    print(f"X_pool shape: {X_pool.shape}")
    print(f"X_val shape:  {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")

    history = run_lipo_spearman_over_time(
        X_pool=X_pool,
        y_pool=y_pool,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        seed=args.seed,
        init_train_size=args.init_train_size,
        batch_size=args.batch_size,
        iteration=args.iteration,
        pca_components=args.pca_components,
        uq=args.uq,
    )

    out_csv = out_dir / f"lipo_{safe_label}_{args.uq}_{args.split_mode}_spearman_over_time.csv"
    np.savetxt(
        out_csv,
        np.array([
            [
                h["iteration"],
                h["n_labeled"],
                h["val_spearman"],
                h["val_p"],
                h["test_spearman"],
                h["test_p"],
                h["RMSE_val"],
                h["RMSE_test"],
                h["R2_val"],
                h["R2_test"],
            ]
            for h in history
        ]),
        delimiter=",",
        header="iteration,n_labeled,val_spearman,val_p,test_spearman,test_p,RMSE_val,RMSE_test,R2_val,R2_test",
        comments="",
    )

    out_png = out_dir / f"lipo_{safe_label}_{args.uq}_{args.split_mode}_spearman_over_time.png"

    plot_history(
        history,
        out_png,
        title=f"Lipo {label}: Spearman(|error|, GP std) over AL iterations",
    )

    print(f"\nSaved CSV:  {out_csv}")
    print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()