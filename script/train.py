import os
import sys
import argparse
import json
import pickle
from sklearn.model_selection import train_test_split

from model.AL_pipeline import run_gp_active_learning
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed, get_Xy, summarize_single_history
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN


parser = argparse.ArgumentParser(description="Run repeated active learning experiments.")
parser.add_argument("--dataset", type=str, default="permeability",
                    help="dataset name")
parser.add_argument("--representation", type=str, default="ecfp")
parser.add_argument("--GNN", type=str, default="Chemprop")
parser.add_argument("--model_type", type=str, default="rf", choices=["rf", "gp"],
                    help="base regressor type")
parser.add_argument("--uq", type=str, default="PI",
                    help="acquisition function, PI / EI / UCB / random")
parser.add_argument("--repeats", type=int, default=10,
                    help="independent experiment repeats")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--init_train_size", type=int, default=200,
                    help="initial training set size for active learning")
parser.add_argument("--iteration", type=int, default=15,
                    help="number of active learning iterations")
parser.add_argument("--batch_size", type=int, default=50,
                    help="active learning batch size")
args = parser.parse_args()

if args.representation == "GNN":
    exp_name = f"{args.dataset}_{args.GNN}_{args.uq}"
else:
    exp_name = f"{args.dataset}_{args.representation}_{args.uq}"

save_path = os.path.join("./results", exp_name)
os.makedirs(save_path, exist_ok=True)

print("Experiment settings:")
for k, v in vars(args).items():
    print(f"  {k}: {v}")

set_seed(args.seed)
all_runs = []

for r in range(args.repeats):
    seed = args.seed + r
    print(f"\n=== Running repeat {r+1}/{args.repeats} with seed={seed} ===")

    if r == 0:
        if args.dataset == "permeability":
            builder = MoleculeDatasetBuilder(
                representation=args.representation,
                custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
                custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
            )
        else:
            builder = MoleculeDatasetBuilder(
                representation=args.representation,
                split="scaffold",
                val_ratio=0.2,
                seed=42,  # Fix the test set split
                molnet_name=args.dataset,
            )
        trainval_set, test_set = builder.build()

        pickle.dump(trainval_set, open(os.path.join(save_path, "trainval_set.pkl"), "wb"))
        pickle.dump(test_set, open(os.path.join(save_path, "test_set.pkl"), "wb"))
    else:
        trainval_set = pickle.load(open(os.path.join(save_path, "trainval_set.pkl"), "rb"))
        test_set = pickle.load(open(os.path.join(save_path, "test_set.pkl"), "rb"))

    sys.stdout.flush()

    train_set, val_set = split_train_val(
            trainval_set,
            split="scaffold",
            val_ratio=0.2,
            seed=seed,
        )

    if args.representation in ["ecfp", "rdkit", "unimol"]:
        X_pool, y_pool = get_Xy(train_set)
        X_val, y_val = get_Xy(val_set)
        X_test, y_test = get_Xy(test_set)
    elif args.representation == "GNN":
        if r == 0:
            train_list = build_pyg_dataset(train_set, use_repr=False)
            val_list = build_pyg_dataset(val_set, use_repr=False)
            test_list = build_pyg_dataset(test_set, use_repr=False)
            pickle.dump(train_list, open(os.path.join(save_path, "train_graphs.pkl"), "wb"))
            pickle.dump(val_list, open(os.path.join(save_path, "val_graphs.pkl"), "wb"))
            pickle.dump(test_list, open(os.path.join(save_path, "test_graphs.pkl"), "wb"))
        else:
            train_list = pickle.load(open(os.path.join(save_path, "train_graphs.pkl"), "rb"))
            val_list = pickle.load(open(os.path.join(save_path, "val_graphs.pkl"), "rb"))
            test_list = pickle.load(open(os.path.join(save_path, "test_graphs.pkl"), "rb"))

        sys.stdout.flush()
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
            train_list, val_list, test_list,
            save_dir=save_path,
            GNN=args.GNN,
            epochs=50,
            batch_size=50,
            seed=seed,
            fuse_repr=False,
        )

    history = run_gp_active_learning(X_pool, y_pool, X_val, y_val,
                                     X_test, y_test, seed,
                                     strategy=args.uq,
                                     n_initial=args.init_train_size,
                                     n_iterations=args.iteration,
                                     n_batch=args.batch_size)
    summarize_single_history(history)

    history_records = [
        {
            "round": h["round"],
            "n_labeled": h["n_labeled"],
            "RMSE_val": h["RMSE_val"],
            "R2_val": h["R2_val"],
            "RMSE_test": h["RMSE_test"],
            "R2_test": h["R2_test"],
        }
        for h in history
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
