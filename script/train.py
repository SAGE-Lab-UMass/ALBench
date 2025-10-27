import os
import argparse
import json
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split

from model.ft_pipeline import build_best_model
from model.AL_pipeline import ActiveLearningPipeline, Model, run_pipeline
from acquisition.acq_func import get_acquisition_function
from data.dataset import get_al_dataset
from data.fingerprint import smiles_to_ecfp

import sys


parser = argparse.ArgumentParser(description="Run repeated active learning experiments.")
parser.add_argument("--dataset", type=str, default="permeability",
                    help="dataset name")
parser.add_argument("--representation", type=str, default="ecfp")
parser.add_argument("--model_type", type=str, default="rf", choices=["rf", "gp"],
                    help="base regressor type")
parser.add_argument("--uq", type=str, default="pi",
                    help="acquisition function, pi / ei / ucb / random")
parser.add_argument("--repeats", type=int, default=10,
                    help="independent experiment repeats")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--init_train_size", type=int, default=500,
                    help="initial training set size for active learning")
parser.add_argument("--batch_size", type=int, default=25,
                    help="active learning batch size")
args = parser.parse_args()

exp_name = f"{args.dataset}_{args.model_type}_{args.uq}"
save_path = os.path.join("./results", exp_name)
os.makedirs(save_path, exist_ok=True)

print("Experiment settings:")
for k, v in vars(args).items():
    print(f"  {k}: {v}")

all_runs = []

for r in range(args.repeats):
    seed = args.seed + r
    print(f"\n=== Running repeat {r+1}/{args.repeats} with seed={seed} ===")

    # Encapsulate a get_dataset():
    # get data from MoleculeNet or permeability,
    # generate different representations,
    # and split them via random/scaffold methods
    X_col = "ecfp"
    y_col = "MTB Standardized Residuals"

    if r == 0:
        data = pd.read_csv("./data/siegrist_clean_mtb1600.csv")
        data["ecfp"] = data["Smiles"].apply(smiles_to_ecfp)
        df = data[[X_col, y_col]].dropna(subset=[X_col]).reset_index(drop=True)
        X = np.stack(df["ecfp"].values)
        y = df[y_col].to_numpy()

        with open(os.path.join(save_path, "processed_data.pkl"), "wb") as f:
            pickle.dump(df, f)
        np.save(os.path.join(save_path, f"{args.representation}_X.npy"), X)
        np.save(os.path.join(save_path, f"{args.representation}_y.npy"), y)

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=500, random_state=seed)

        base_regressor = build_best_model(X_tr, y_tr,
                                        model_type=args.model_type,
                                        seed=seed, n_iter=10,
                                        cv_splits=3, scoring="r2")
        with open(os.path.join(save_path, "best_model.pkl"), "wb") as f:
            pickle.dump(base_regressor, f)
    else:
        with open(os.path.join(save_path, "processed_data.pkl"), "rb") as f:
            data = pickle.load(f)
        X = np.load(os.path.join(save_path, f"{args.representation}_X.npy"))
        y = np.load(os.path.join(save_path, f"{args.representation}_y.npy"))

        with open(os.path.join(save_path, "best_model.pkl"), "rb") as f:
            base_regressor = pickle.load(f)
    sys.stdout.flush()

    # The seed to split test set is fixed across repeats for fair comparison
    # But here's still a data leakage issue since the previous cross-val didn't exclude test set
    pool_dataset, initial_idx_pool, y_true_full_pool, oracle, X_test, y_test = get_al_dataset(data, X_col, y_col,
                                                                                        initial_size=args.init_train_size)
    acq_func = get_acquisition_function(args.uq, pool_dataset, minimize=True)

    pipeline = ActiveLearningPipeline(
        data=pool_dataset,
        base_model=Model(base_regressor),
        n_models=1,
        acquisition=acq_func,
        oracle=oracle,
        batch_size=25,
        random_state=seed,
        X_test=X_test,
        y_test=y_test,
    )

    history = run_pipeline(pipeline, initial_idx_pool, y_true_full_pool)

    history_records = [
        {
            "round": i,
            "n_labeled": m.get("n_labeled"),
            "MAE": m.get("MAE"),
            "RMSE": m.get("RMSE"),
            "R2": m.get("R2"),
        }
        for i, m in enumerate(history, start=1)
    ]

    run_record = {
        "repeat": r,
        "seed": seed,
        "model_type": args.model_type,
        "uq": args.uq,
        "results": history_records,  # list[dict]
    }

    all_runs.append(run_record)

# Save all runs to a single JSON file
with open(os.path.join(save_path, "results.json"), "w") as f:
    json.dump(all_runs, f, indent=2)
print(f"\nAll experiments completed. Results saved to {save_path}/results.json")

"""
Results JSON structure:
[
    {
    "repeat": 0,
    "seed": 42,
    "model_type": "rf",
    "uq": "pi",
    "results": [
        {"round": 1, "n_labeled": 525, "MAE": ..., "RMSE": ..., "R2": ...},
        {"round": 2, "n_labeled": 550, "MAE": ..., "RMSE": ..., "R2": ...},
        ...
    ]
    },
    {
    "repeat": 1,
    "seed": 43,
    ...
    },
    ...
]
"""
