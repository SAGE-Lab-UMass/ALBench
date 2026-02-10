# script/append_rf_baseline.py
import os
import sys
import csv
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import get_Xy, get_fuse_Xy, set_seed
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN
from model.AL_pipeline import run_rf_once


def append_row(csv_path: str, row: dict):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="permeability")
    ap.add_argument("--repr_1", type=str, required=True)
    ap.add_argument("--repr_2", type=str, default=None)

    ap.add_argument("--out_csv", type=str, default="results/rf_baselines.csv")

    # split control
    ap.add_argument("--test_seed", type=int, default=42,
                    help="Seed used to fix trainval/test split for non-permeability datasets (matches train.py).")
    ap.add_argument("--split_seed", type=int, default=42,
                    help="Seed used to split trainval into train/val for this baseline run.")
    ap.add_argument("--rf_seed", type=int, default=42,
                    help="Seed passed into run_rf_once (affects PCA/RF randomness).")

    # RF params
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--max_depth", type=int, default=None)

    # GNN params (only used if repr is Chemprop/AttentiveFP or hybrid with them)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--gnn_save_dir", type=str, default="results/_gnn_baseline_cache")

    # permeability split files (match train.py)
    ap.add_argument("--custom_trainval", type=str,
                    default="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv")
    ap.add_argument("--custom_test", type=str,
                    default="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv")

    args = ap.parse_args()
    os.makedirs(args.gnn_save_dir, exist_ok=True)

    set_seed(args.rf_seed)

    # -----------------------------
    # 1) Build dataset (repr-specific)
    # -----------------------------
    if args.dataset == "permeability":
        builder = MoleculeDatasetBuilder(
            repr_1=args.repr_1,
            repr_2=args.repr_2,
            custom_trainval=args.custom_trainval,
            custom_test=args.custom_test,
        )
    else:
        builder = MoleculeDatasetBuilder(
            repr_1=args.repr_1,
            repr_2=args.repr_2,
            split="scaffold",
            val_ratio=0.2,
            seed=args.test_seed,  # same idea as train.py: fix test split
            molnet_name=args.dataset,
        )

    trainval_set, test_set = builder.build()

    # -----------------------------
    # 2) Train/val split (fixed per run)
    # -----------------------------
    train_set, val_set = split_train_val(
        trainval_set,
        split="scaffold",
        val_ratio=0.2,
        seed=args.split_seed,
    )

    # -----------------------------
    # 3) Build X/y depending on repr mode
    # -----------------------------
    use_gnn = False

    fixed = ["ecfp", "rdkit", "unimol"]
    gnn = ["Chemprop", "AttentiveFP"]

    if args.repr_1 in fixed and args.repr_2 is None:
        X_train, y_train, _ = get_Xy(train_set, args.repr_1, return_smiles=True)
        X_val, y_val = get_Xy(val_set, args.repr_1)
        X_test, y_test = get_Xy(test_set, args.repr_1)

    elif args.repr_1 in gnn and args.repr_2 is None:
        use_gnn = True
        train_list = build_pyg_dataset(train_set)
        val_list = build_pyg_dataset(val_set)
        test_list = build_pyg_dataset(test_set)

        X_train, y_train, X_val, y_val, X_test, y_test = run_GNN(
            train_list, val_list, test_list,
            save_dir=args.gnn_save_dir,
            GNN=args.repr_1,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.rf_seed,
        )

    elif (args.repr_1 in fixed and args.repr_2 in fixed):
        # fused fixed (only if you actually call it this way)
        X_train, y_train, _ = get_fuse_Xy(train_set, args.repr_1, args.repr_2, return_smiles=True)
        X_val, y_val = get_fuse_Xy(val_set, args.repr_1, args.repr_2)
        X_test, y_test = get_fuse_Xy(test_set, args.repr_1, args.repr_2)

    elif ((args.repr_1 in fixed and args.repr_2 in gnn) or (args.repr_2 in fixed and args.repr_1 in gnn)):
        # hybrid: GNN + sec_repr
        use_gnn = True
        gnn_repr = args.repr_1 if args.repr_1 in gnn else args.repr_2
        sec_repr = args.repr_2 if gnn_repr == args.repr_1 else args.repr_1

        train_list = build_pyg_dataset(train_set, sec_repr)
        val_list = build_pyg_dataset(val_set, sec_repr)
        test_list = build_pyg_dataset(test_set, sec_repr)

        X_train, y_train, X_val, y_val, X_test, y_test = run_GNN(
            train_list, val_list, test_list,
            save_dir=args.gnn_save_dir,
            GNN=gnn_repr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.rf_seed,
            sec_repr=sec_repr,
        )
    else:
        raise ValueError(f"Unsupported repr combo: repr_1={args.repr_1}, repr_2={args.repr_2}")

    # -----------------------------
    # 4) RF baseline + metrics
    # -----------------------------
    hist = run_rf_once(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        seed=args.rf_seed,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )[0]

    row = {
        "dataset": args.dataset,
        "model": "rf",
        "repr_1": args.repr_1,
        "repr_2": args.repr_2 or "none",
        "test_seed": int(args.test_seed),
        "split_seed": int(args.split_seed),
        "rf_seed": int(args.rf_seed),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "R2_test": float(hist["R2_test"]),
        "RMSE_test": float(hist["RMSE_test"]),
        "R2_val": float(hist["R2_val"]),
        "RMSE_val": float(hist["RMSE_val"]),
    }

    append_row(args.out_csv, row)
    print(f"Appended baseline row to {args.out_csv}: {row}")


if __name__ == "__main__":
    main()
