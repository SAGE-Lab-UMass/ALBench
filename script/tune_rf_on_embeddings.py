import os
import json
import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, make_scorer


def neg_rmse_scorer():
    def _neg_rmse(y_true, y_pred):
        return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return make_scorer(_neg_rmse, greater_is_better=True)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    parser = argparse.ArgumentParser(description="Tune RF hyperparameters on saved GNN embeddings.")
    parser.add_argument("--emb_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_iter", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=-1)
    args = parser.parse_args()

    X_train = np.load(os.path.join(args.emb_dir, "X_train.npy"))
    y_train = np.load(os.path.join(args.emb_dir, "y_train.npy"))
    X_val = np.load(os.path.join(args.emb_dir, "X_val.npy"))
    y_val = np.load(os.path.join(args.emb_dir, "y_val.npy"))
    X_test = np.load(os.path.join(args.emb_dir, "X_test.npy"))
    y_test = np.load(os.path.join(args.emb_dir, "y_test.npy"))

    print(f"Loaded embeddings from {args.emb_dir}")
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    rf = RandomForestRegressor(random_state=args.seed, n_jobs=-1)

    param_distributions = {
        "n_estimators": [200, 300, 500, 800, 1200],
        "max_depth": [None, 8, 12, 16, 24, 32, 48],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "bootstrap": [True],
    }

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

    search.fit(X_train, y_train)

    best_params = search.best_params_
    best_cv_rmse = -float(search.best_score_)

    # Fit best model on full train embeddings and evaluate on val/test embeddings
    best_rf = RandomForestRegressor(random_state=args.seed, n_jobs=-1, **best_params)
    best_rf.fit(X_train, y_train)

    val_rmse = rmse(y_val, best_rf.predict(X_val))
    test_rmse = rmse(y_test, best_rf.predict(X_test))

    print("\n===== BEST RF PARAMS (CV on X_train) =====")
    print(f"Best mean CV RMSE: {best_cv_rmse:.6f}")
    print(f"Val RMSE (best RF trained on full train):  {val_rmse:.6f}")
    print(f"Test RMSE (best RF trained on full train): {test_rmse:.6f}")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    payload = {
        "emb_dir": args.emb_dir,
        "seed": args.seed,
        "cv": f"KFold(n_splits={args.n_splits}, shuffle=True)",
        "n_iter": args.n_iter,
        "best_mean_cv_rmse": best_cv_rmse,
        "val_rmse_best_rf": val_rmse,
        "test_rmse_best_rf": test_rmse,
        "best_rf_params": best_params,
    }

    with open(os.path.join(args.emb_dir, "best_params.json"), "w") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame(search.cv_results_).to_csv(os.path.join(args.emb_dir, "cv_results.csv"), index=False)

    print(f"\nSaved:")
    print(f"  {os.path.join(args.emb_dir, 'best_params.json')}")
    print(f"  {os.path.join(args.emb_dir, 'cv_results.csv')}")


if __name__ == "__main__":
    main()
