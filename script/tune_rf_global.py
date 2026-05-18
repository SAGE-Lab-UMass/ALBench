# script/tune_rf_global_from_saved_embeddings.py
import os
import json
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterSampler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_rep_folder(rep_dir: str):
    """Loads X_train/X_val(/X_test) + y_* from a representation folder."""
    need = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy"]
    for fn in need:
        path = os.path.join(rep_dir, fn)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}")

    X_train = np.load(os.path.join(rep_dir, "X_train.npy"))
    y_train = np.load(os.path.join(rep_dir, "y_train.npy"))
    X_val = np.load(os.path.join(rep_dir, "X_val.npy"))
    y_val = np.load(os.path.join(rep_dir, "y_val.npy"))

    # Optional test
    X_test_path = os.path.join(rep_dir, "X_test.npy")
    y_test_path = os.path.join(rep_dir, "y_test.npy")
    X_test = np.load(X_test_path) if os.path.exists(X_test_path) else None
    y_test = np.load(y_test_path) if os.path.exists(y_test_path) else None

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Global RF tuning across saved embedding folders: choose ONE RF hyperparameter set minimizing average val RMSE."
    )
    parser.add_argument("--emb_root", type=str, default="./results/rf_tuning_gnn",
                        help="Root dir containing representation folders (e.g., AttentiveFP_ecfp, Chemprop_rdkit, ...)")
    parser.add_argument("--reps", type=str, default=None,
                        help="Comma-separated list of folder names to include. If omitted, uses all subfolders under emb_root.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_iter", type=int, default=200, help="How many RF configs to sample and evaluate.")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--out_dir", type=str, default="./results/rf_global_best",
                        help="Where to save global tuning outputs.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- discover reps (folder names) ---
    if args.reps:
        rep_names = [r.strip() for r in args.reps.split(",") if r.strip()]
    else:
        rep_names = sorted([
            d for d in os.listdir(args.emb_root)
            if os.path.isdir(os.path.join(args.emb_root, d))
        ])

    if not rep_names:
        raise ValueError(f"No representation folders found under {args.emb_root}")

    # --- load all reps ---
    rep_data = []
    for rep in rep_names:
        rep_dir = os.path.join(args.emb_root, rep)
        data = load_rep_folder(rep_dir)
        rep_data.append((rep, data))
    print(f"Loaded {len(rep_data)} representation folders from {args.emb_root}")
    for rep, data in rep_data:
        print(f"  {rep}: train {data['X_train'].shape}, val {data['X_val'].shape}")

    # --- global RF search space ---
    param_distributions = {
        "n_estimators": [200, 300, 500, 800, 1200],
        "max_depth": [None, 8, 12, 16, 24, 32, 48],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "bootstrap": [True],
    }

    configs = list(ParameterSampler(param_distributions, n_iter=args.n_iter, random_state=args.seed))
    print(f"\nEvaluating {len(configs)} shared RF configs across all reps...")

    rows = []
    best = None

    for cfg_id, cfg in enumerate(configs):
        val_rmses = []
        test_rmses = []

        for rep, data in rep_data:
            model = RandomForestRegressor(
                random_state=args.seed,
                n_jobs=args.n_jobs,
                **cfg,
            )
            model.fit(data["X_train"], data["y_train"])

            pred_val = model.predict(data["X_val"])
            rep_val_rmse = rmse(data["y_val"], pred_val)
            val_rmses.append(rep_val_rmse)

            rep_test_rmse = None
            if data["X_test"] is not None and data["y_test"] is not None:
                pred_test = model.predict(data["X_test"])
                rep_test_rmse = rmse(data["y_test"], pred_test)
                test_rmses.append(rep_test_rmse)

            rows.append({
                "cfg_id": cfg_id,
                "rep": rep,
                "val_rmse": rep_val_rmse,
                "test_rmse": rep_test_rmse,
                **cfg,
            })

        mean_val = float(np.mean(val_rmses))
        median_val = float(np.median(val_rmses))
        worst_val = float(np.max(val_rmses))

        mean_test = float(np.mean(test_rmses)) if test_rmses else None
        worst_test = float(np.max(test_rmses)) if test_rmses else None

        if best is None or mean_val < best["mean_val_rmse"]:
            best = {
                "cfg_id": cfg_id,
                "mean_val_rmse": mean_val,
                "median_val_rmse": median_val,
                "worst_val_rmse": worst_val,
                "mean_test_rmse": mean_test,
                "worst_test_rmse": worst_test,
                "params": cfg,
            }

        if (cfg_id + 1) % 10 == 0:
            print(f"[{cfg_id+1:4d}/{len(configs)}] best mean val RMSE so far: {best['mean_val_rmse']:.6f}")

    df = pd.DataFrame(rows)
    all_csv = os.path.join(args.out_dir, "global_rf_all_results.csv")
    df.to_csv(all_csv, index=False)

    best_cfg_id = best["cfg_id"]
    best_per_rep = df[df["cfg_id"] == best_cfg_id][["rep", "val_rmse", "test_rmse"]].sort_values("val_rmse")
    best_per_rep_csv = os.path.join(args.out_dir, "global_best_per_rep.csv")
    best_per_rep.to_csv(best_per_rep_csv, index=False)

    payload = {
        "emb_root": args.emb_root,
        "reps_included": rep_names,
        "seed": args.seed,
        "n_iter": args.n_iter,
        "objective": "minimize mean val RMSE across representation folders",
        "best_cfg_id": best_cfg_id,
        "best_mean_val_rmse": best["mean_val_rmse"],
        "best_median_val_rmse": best["median_val_rmse"],
        "best_worst_val_rmse": best["worst_val_rmse"],
        "best_mean_test_rmse": best["mean_test_rmse"],
        "best_worst_test_rmse": best["worst_test_rmse"],
        "best_rf_params": best["params"],
        "notes": "Each cfg trained on each rep's X_train/y_train and scored on that rep's X_val/y_val. Same cfg list shared across reps.",
    }
    best_json = os.path.join(args.out_dir, "global_best_params.json")
    with open(best_json, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n===== GLOBAL BEST RF PARAMS (lowest average val RMSE) =====")
    print(f"Best cfg_id: {best_cfg_id}")
    print(f"Mean val RMSE across reps:   {best['mean_val_rmse']:.6f}")
    print(f"Median val RMSE across reps: {best['median_val_rmse']:.6f}")
    print(f"Worst  val RMSE across reps: {best['worst_val_rmse']:.6f}")
    if best["mean_test_rmse"] is not None:
        print(f"Mean test RMSE across reps:  {best['mean_test_rmse']:.6f}")
        print(f"Worst test RMSE across reps: {best['worst_test_rmse']:.6f}")
    print("Best hyperparameters:")
    for k, v in best["params"].items():
        print(f"  {k}: {v}")

    print("\nSaved:")
    print(f"  {best_json}")
    print(f"  {best_per_rep_csv}")
    print(f"  {all_csv}")


if __name__ == "__main__":
    main()