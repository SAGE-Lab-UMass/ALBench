import os
import sys
import json
import argparse
import numpy as np

from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, make_scorer


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_tools.dataset import MoleculeDatasetBuilder
from utils.helpers import set_seed, get_Xy


def neg_rmse_scorer():
    """RandomizedSearchCV maximizes score; return negative RMSE so lower RMSE is better."""
    def _neg_rmse(y_true, y_pred):
        return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return make_scorer(_neg_rmse, greater_is_better=True)


def main():
    parser = argparse.ArgumentParser(description="Simple RF hyperparameter tuning on full permeability train set (no scaffold splits).")
    parser.add_argument("--repr_1", type=str, default="rdkit", help="rdkit/ecfp/unimol")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5, help="KFold splits")
    parser.add_argument("--n_iter", type=int, default=60, help="RandomizedSearch trials")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--out_dir", type=str, default="./results/rf_tuning_simple")
    args = parser.parse_args()

    set_seed(args.seed)
    np.random.seed(args.seed)

    # --- Load training data from custom_trainval ---
    builder = MoleculeDatasetBuilder(
        repr_1=args.repr_1,
        repr_2=None,
        custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
        custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
    )
    train_set, _ = builder.build()  # ignore test; tuning only

    X, y = get_Xy(train_set, args.repr_1)
    X = np.asarray(X)
    y = np.asarray(y)

    print(f"\nLoaded train set: n={len(y)}, d={X.shape[1]}, repr_1={args.repr_1}")

    # --- Model ---
    rf = RandomForestRegressor(random_state=args.seed, n_jobs=-1)

    # --- Hyperparameter search space (RF only) ---
    param_distributions = {
        "n_estimators": [200, 300, 500, 800, 1200],
        "max_depth": [None, 8, 12, 16, 24, 32, 48],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "bootstrap": [True],
    }

    # --- CV (no grouping) ---
    cv = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=args.n_iter,
        scoring=neg_rmse_scorer(),
        cv=cv,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        verbose=2,
        return_train_score=True,
    )

    search.fit(X, y)

    best_params = search.best_params_
    best_cv_rmse = -float(search.best_score_)

    print("\n===== BEST RF HYPERPARAMETERS (plain KFold CV) =====")
    print(f"Best mean CV RMSE: {best_cv_rmse:.6f}")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # --- Save ---
    os.makedirs(args.out_dir, exist_ok=True)

    payload = {
        "dataset": "permeability",
        "repr_1": args.repr_1,
        "seed": args.seed,
        "cv": f"KFold(n_splits={args.n_splits}, shuffle=True)",
        "n_iter": args.n_iter,
        "best_mean_cv_rmse": best_cv_rmse,
        "best_rf_params": best_params,
    }

    with open(os.path.join(args.out_dir, "best_params.json"), "w") as f:
        json.dump(payload, f, indent=2)

    # full results table
    import pandas as pd
    pd.DataFrame(search.cv_results_).to_csv(os.path.join(args.out_dir, "cv_results.csv"), index=False)

    print(f"\nSaved:")
    print(f"  {os.path.join(args.out_dir, 'best_params.json')}")
    print(f"  {os.path.join(args.out_dir, 'cv_results.csv')}")


if __name__ == "__main__":
    main()
