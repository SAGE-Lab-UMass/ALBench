import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

    
import argparse
import json
import pickle
import pandas as pd

from model.AL_pipeline_exp_A import run_gp_active_learning, run_GNN_gp_active_learning, run_gp_once, run_rf_active_learning, run_GNN_rf_active_learning, run_rf_once
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed, get_Xy, get_fuse_Xy, summarize_single_history
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline_exp_A import run_GNN


parser = argparse.ArgumentParser(description="Run repeated active learning experiments.")
parser.add_argument("--dataset", type=str, default="permeability",
                    help="dataset name")
parser.add_argument("--repr_1", type=str, default="ecfp")
parser.add_argument("--repr_2", type=str, default=None)
parser.add_argument("--model_type", type=str, default="gp", choices=["rf", "gp"],
                    help="base regressor type")
parser.add_argument("--uq", type=str, default=None,
                    help="acquisition function, random / greedy / UCB / EI / PI. None for baseline")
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

if args.repr_1 and args.repr_2:
    exp_name = f"{args.dataset}_{args.repr_1}_{args.repr_2}_{args.uq}_{args.model_type}"
elif args.repr_1 and not args.repr_2:
    exp_name = f"{args.dataset}_{args.repr_1}_{args.uq}_{args.model_type}"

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
                repr_1=args.repr_1,
                repr_2=args.repr_2,
                custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
                custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
            )
        else:
            builder = MoleculeDatasetBuilder(
                repr_1=args.repr_1,
                repr_2=args.repr_2,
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

    use_gnn = False
    gnn_history = None

    # Fixed repr only
    if args.repr_1 in ["ecfp", "rdkit", "unimol"] and not args.repr_2:
        X_pool, y_pool, smiles_pool = get_Xy(train_set, args.repr_1, return_smiles=True)
        X_val, y_val = get_Xy(val_set, args.repr_1)
        X_test, y_test = get_Xy(test_set, args.repr_1)
    # GNN repr only
    elif args.repr_1 in ["Chemprop", "AttentiveFP"] and not args.repr_2:
        use_gnn = True
        if r == 0:
            train_list = build_pyg_dataset(train_set)
            val_list = build_pyg_dataset(val_set)
            test_list = build_pyg_dataset(test_set)
            pickle.dump(train_list, open(os.path.join(save_path, "train_graphs.pkl"), "wb"))
            pickle.dump(val_list, open(os.path.join(save_path, "val_graphs.pkl"), "wb"))
            pickle.dump(test_list, open(os.path.join(save_path, "test_graphs.pkl"), "wb"))
        else:
            train_list = pickle.load(open(os.path.join(save_path, "train_graphs.pkl"), "rb"))
            val_list = pickle.load(open(os.path.join(save_path, "val_graphs.pkl"), "rb"))
            test_list = pickle.load(open(os.path.join(save_path, "test_graphs.pkl"), "rb"))
        sys.stdout.flush()
        if args.uq:
            if args.model_type == "gp":
                gnn_history = run_GNN_gp_active_learning(
                    train_list, val_list, test_list,
                    smiles_pool=pd.Series([s["smiles"] for s in train_set]),
                    save_dir=save_path,
                    GNN=args.repr_1,
                    epochs=50, batch_size=50,
                    seed=seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
            else:  # RF
                gnn_history = run_GNN_rf_active_learning(
                    train_list, val_list, test_list,
                    smiles_pool=pd.Series([s["smiles"] for s in train_set]),
                    save_dir=save_path,
                    GNN=args.repr_1,
                    epochs=50, batch_size=50,
                    seed=seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
        else:
            X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
                train_list, val_list, test_list,
                save_dir=save_path,
                GNN=args.repr_1,
                epochs=50,
                batch_size=50,
                seed=seed,
            )
    # Fuse FM + fixed representations
    elif args.repr_1 in ["ecfp", "rdkit", "unimol"] and args.repr_2 in ["ecfp", "rdkit", "unimol"]:
        X_pool, y_pool, smiles_pool = get_fuse_Xy(train_set, args.repr_1, args.repr_2, return_smiles=True)
        X_val, y_val = get_fuse_Xy(val_set, args.repr_1, args.repr_2)
        X_test, y_test = get_fuse_Xy(test_set, args.repr_1, args.repr_2)
    # Fuse fixed + GNN | FM + GNN
    elif (args.repr_1 in ["ecfp", "rdkit", "unimol"] and args.repr_2 in ["Chemprop", "AttentiveFP"]) or \
         (args.repr_2 in ["ecfp", "rdkit", "unimol"] and args.repr_1 in ["Chemprop", "AttentiveFP"]):
        use_gnn = True
        gnn_repr = args.repr_1 if args.repr_1 in ["Chemprop","AttentiveFP"] else args.repr_2
        sec_repr = args.repr_2 if gnn_repr == args.repr_1 else args.repr_1

        if r == 0:
            train_list = build_pyg_dataset(train_set, sec_repr)
            val_list = build_pyg_dataset(val_set, sec_repr)
            test_list = build_pyg_dataset(test_set, sec_repr)
            pickle.dump(train_list, open(os.path.join(save_path, "train_graphs.pkl"), "wb"))
            pickle.dump(val_list, open(os.path.join(save_path, "val_graphs.pkl"), "wb"))
            pickle.dump(test_list, open(os.path.join(save_path, "test_graphs.pkl"), "wb"))
        else:
            train_list = pickle.load(open(os.path.join(save_path, "train_graphs.pkl"), "rb"))
            val_list = pickle.load(open(os.path.join(save_path, "val_graphs.pkl"), "rb"))
            test_list = pickle.load(open(os.path.join(save_path, "test_graphs.pkl"), "rb"))
        sys.stdout.flush()
        if args.uq:
            if args.model_type == "gp":
                gnn_history = run_GNN_gp_active_learning(
                    train_list, val_list, test_list,
                    smiles_pool=pd.Series([s["smiles"] for s in train_set]),
                    save_dir=save_path,
                    GNN=gnn_repr,
                    epochs=50, batch_size=50,
                    sec_repr=sec_repr,
                    seed=seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
            else:
                gnn_history = run_GNN_rf_active_learning(
                    train_list, val_list, test_list,
                    smiles_pool=pd.Series([s["smiles"] for s in train_set]),
                    save_dir=save_path,
                    GNN=gnn_repr,
                    epochs=50, batch_size=50,
                    sec_repr=sec_repr,
                    seed=seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
        else:
            X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
                train_list, val_list, test_list,
                save_dir=save_path,
                GNN=gnn_repr,
                epochs=50,
                batch_size=50,
                seed=seed,
                sec_repr=sec_repr,
            )

    if args.uq:
        if use_gnn:
            history = gnn_history
        else:
            if args.model_type == "gp":
                history = run_gp_active_learning(
                    X_pool, y_pool, X_val, y_val,
                    X_test, y_test, smiles_pool,
                    seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
            else:  # RF
                history = run_rf_active_learning(
                    X_pool, y_pool, X_val, y_val,
                    X_test, y_test, smiles_pool,
                    seed,
                    strategy=args.uq,
                    n_initial=args.init_train_size,
                    n_iterations=args.iteration,
                    n_batch=args.batch_size
                )
    else:
        if args.model_type == "gp":
            history = run_gp_once(
                X_pool, y_pool, X_val, y_val,
                X_test, y_test, seed
            )
        else:
            history = run_rf_once(
                X_pool, y_pool, X_val, y_val,
                X_test, y_test, seed
            )
    summarize_single_history(history)  # Print summary

    history_records = [
        {
            "round": h["round"],
            "n_labeled": h["n_labeled"],
            "RMSE_val": h["RMSE_val"],
            "R2_val": h["R2_val"],
            "RMSE_test": h["RMSE_test"],
            "R2_test": h["R2_test"],
            "retrieval_rate_test": h["retrieval_rate_test"] if "retrieval_rate_test" in h else None,
            "top_retrieval": h["top_retrieval"] if "top_retrieval" in h else None,
            "scaffold_retrieval": h["scaffold_retrieval"] if "scaffold_retrieval" in h else None,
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
