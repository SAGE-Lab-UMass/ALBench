import os
import sys
import json
import argparse
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_tools.dataset import MoleculeDatasetBuilder
from utils.helpers import set_seed
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN


def random_split(dataset, val_ratio=0.2, seed=42):
    """Simple random split of a python list dataset into train/val."""
    rng = np.random.default_rng(seed)
    n = len(dataset)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(round(val_ratio * n))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    train_set = [dataset[i] for i in train_idx]
    val_set = [dataset[i] for i in val_idx]
    return train_set, val_set, train_idx.tolist(), val_idx.tolist()


def main():
    parser = argparse.ArgumentParser(description="Extract GNN (and optional fusion) embeddings with a proper val split.")
    parser.add_argument("--gnn_repr", type=str, required=True, choices=["Chemprop", "AttentiveFP"])
    parser.add_argument("--sec_repr", type=str, default=None, choices=[None, "rdkit", "ecfp"], nargs="?")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load trainval + test exactly like your main code does
    builder = MoleculeDatasetBuilder(
        repr_1=args.gnn_repr,
        repr_2=args.sec_repr,
        custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
        custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
    )
    trainval_set, test_set = builder.build()

    # Proper val split (random, no scaffold)
    train_set, val_set, train_idx, val_idx = random_split(
        trainval_set, val_ratio=args.val_ratio, seed=args.seed
    )

    # Build PyG datasets (sec_repr enables fusion via data.sec_repr)
    if args.sec_repr:
        train_list = build_pyg_dataset(train_set, args.sec_repr)
        val_list = build_pyg_dataset(val_set, args.sec_repr)
        test_list = build_pyg_dataset(test_set, args.sec_repr)
    else:
        train_list = build_pyg_dataset(train_set)
        val_list = build_pyg_dataset(val_set)
        test_list = build_pyg_dataset(test_set)

    # Train GNN with early stopping on val, then extract representations
    X_train, y_train, X_val, y_val, X_test, y_test = run_GNN(
        train_list=train_list,
        val_list=val_list,
        test_list=test_list,
        save_dir=args.out_dir,
        GNN=args.gnn_repr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        sec_repr=args.sec_repr,
    )

    # Save arrays
    np.save(os.path.join(args.out_dir, "X_train.npy"), np.asarray(X_train))
    np.save(os.path.join(args.out_dir, "y_train.npy"), np.asarray(y_train))
    np.save(os.path.join(args.out_dir, "X_val.npy"), np.asarray(X_val))
    np.save(os.path.join(args.out_dir, "y_val.npy"), np.asarray(y_val))
    np.save(os.path.join(args.out_dir, "X_test.npy"), np.asarray(X_test))
    np.save(os.path.join(args.out_dir, "y_test.npy"), np.asarray(y_test))

    # Save metadata (including split indices)
    meta = {
        "gnn_repr": args.gnn_repr,
        "sec_repr": args.sec_repr,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "d_train": int(np.asarray(X_train).shape[1]),
        "train_idx_in_trainval": train_idx,
        "val_idx_in_trainval": val_idx,
    }
    with open(os.path.join(args.out_dir, "emb_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved embeddings to: {args.out_dir}")
    print(f"X_train: {np.asarray(X_train).shape} | y_train: {np.asarray(y_train).shape}")
    print(f"X_val:   {np.asarray(X_val).shape} | y_val:   {np.asarray(y_val).shape}")
    print(f"X_test:  {np.asarray(X_test).shape} | y_test:  {np.asarray(y_test).shape}")


if __name__ == "__main__":
    main()
