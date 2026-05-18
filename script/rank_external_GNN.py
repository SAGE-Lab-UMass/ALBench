import os
import argparse
import numpy as np
import pandas as pd

import torch
from torch_geometric.loader import DataLoader
from scipy.stats import norm

from model.AL_pipeline import train_gaussian_process
from utils.GNN_utils import build_pyg_dataset
from model.GNN import AttentiveFP  


def compute_ei(mean, std, y_best, xi=0.01):
    std = np.maximum(std, 1e-9)
    imp = y_best - mean - xi
    Z = imp / std
    ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
    ei[std < 1e-9] = 0.0
    return np.maximum(ei, 0.0)


def compute_pi(mean, std, y_best, xi=0.01):
    std = np.maximum(std, 1e-9)
    imp = y_best - mean - xi
    Z = imp / std
    pi = norm.cdf(Z)
    pi[std < 1e-9] = 0.0
    return pi


def normalize(vec):
    v = np.asarray(vec, dtype=float)
    vmin, vmax = float(v.min()), float(v.max())
    if vmax > vmin:
        return (v - vmin) / (vmax - vmin)
    return np.zeros_like(v)


def get_embeddings(model, dataset, device, batch_size=64):
    """
    Run model.representation() over a PyG dataset and return:
        X: (N, D) embeddings
        y: (N,) targets if present, else None
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    all_emb = []
    all_y = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            emb = model.representation(data)   # (batch_size, hidden_dim)
            all_emb.append(emb.cpu().numpy())

            if hasattr(data, "y") and data.y is not None:
                all_y.append(data.y.view(-1).cpu().numpy())

    X = np.concatenate(all_emb, axis=0)
    y = np.concatenate(all_y, axis=0) if all_y else None
    return X, y


def main():
    parser = argparse.ArgumentParser(
        description="Train GNN on siegrist and compute GP-based acquisition scores on Q187 library."
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default="data/siegrist_clean_mtb1600.csv",
        help="Labeled Siegrist dataset CSV.",
    )
    parser.add_argument(
        "--screen_csv",
        type=str,
        default="data/Q1874065_2K_with_SMILES(Q1874065_2K).csv",
        help="External library to score (Q187).",
    )
    parser.add_argument(
        "--smiles_col_train",
        type=str,
        default="Smiles",
        help="SMILES column name in training CSV.",
    )
    parser.add_argument(
        "--smiles_col_screen",
        type=str,
        default="SMILES",
        help="SMILES column name in screening CSV.",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="MTB Standardized Residuals",
        help="Target column in training CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="'cuda' or 'cpu'. If 'cuda' but unavailable, falls back to cpu.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="GNN training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="GNN training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="GNN learning rate.",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=128,
        help="Hidden size for AttentiveFP.",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=3,
        help="Number of GNN layers (AttentiveFP).",
    )
    parser.add_argument(
        "--num_timesteps",
        type=int,
        default=2,
        help="Number of readout refinement steps (AttentiveFP).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--n_components",
        type=int,
        default=50,
        help="Max PCA components in GP.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0,
        help="UCB beta (LCB for minimization).",
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=0.01,
        help="EI/PI exploration param.",
    )
    parser.add_argument(
        "--subset_size",
        type=int,
        default=None,
        help="Optional subset size for GP training.",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default="./results/Q1874065_acq_scores_from_siegrist_gnn.csv",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # --------------------------------------------------------
    # 1) Load CSVs and build sample lists
    # --------------------------------------------------------
    df_train = pd.read_csv(args.train_csv)
    df_screen = pd.read_csv(args.screen_csv)

    print(f"Training rows: {len(df_train)}", flush=True)
    print(f"Screening rows: {len(df_screen)}", flush=True)

    train_samples = [
        {
            "smiles": str(row[args.smiles_col_train]),
            "y": float(row[args.target_col]),
        }
        for _, row in df_train.iterrows()
    ]

    # Give screening set a dummy y so build_pyg_dataset works.
    # These y's are NOT used for training anything.
    screen_samples = [
        {
            "smiles": str(row[args.smiles_col_screen]),
            "y": 0.0,
        }
        for _, row in df_screen.iterrows()
    ]

    # --------------------------------------------------------
    # 2) Build PyG datasets (using your existing utility)
    # --------------------------------------------------------
    print("Building PyG datasets...", flush=True)
    train_dataset = build_pyg_dataset(train_samples)
    screen_dataset = build_pyg_dataset(screen_samples)

    # infer feature dims from first training graph
    g0 = train_dataset[0]
    in_channels = g0.x.size(-1)
    edge_dim = g0.edge_attr.size(-1)

    print(f"in_channels = {in_channels}, edge_dim = {edge_dim}", flush=True)

    # --------------------------------------------------------
    # 3) Initialize and train GNN (AttentiveFP)
    # --------------------------------------------------------
    model = AttentiveFP(
        in_channels=in_channels,
        hidden_channels=args.hidden_dim,
        out_channels=1,
        edge_dim=edge_dim,
        num_layers=args.num_layers,
        num_timesteps=args.num_timesteps,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    print("Training GNN...", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            pred, _ = model(batch)          # (batch_size, 1)
            y = batch.y.view(-1, 1).float() # ensure same shape

            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.num_graphs

        epoch_loss /= len(train_dataset)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | Train MSE: {epoch_loss:.4f}", flush=True)

    # --------------------------------------------------------
    # 4) Extract GNN representations for TRAIN and SCREEN
    # --------------------------------------------------------
    print("Extracting GNN embeddings...", flush=True)
    X_train_gnn, y_train = get_embeddings(model, train_dataset, device, batch_size=args.batch_size)
    X_screen_gnn, _ = get_embeddings(model, screen_dataset, device, batch_size=args.batch_size)

    print(f"GNN train embedding shape:  {X_train_gnn.shape}", flush=True)
    print(f"GNN screen embedding shape: {X_screen_gnn.shape}", flush=True)

    # y_train from embeddings should match CSV labels
    assert y_train is not None and len(y_train) == len(df_train)

    # --------------------------------------------------------
    # 5) Train GP with PCA on GNN embeddings
    # --------------------------------------------------------
    print("Training GP on GNN representations...", flush=True)
    gp, pca, _ = train_gaussian_process(
        X_train=X_train_gnn,
        X_val=X_train_gnn,   # no explicit val set here
        y_train=y_train,
        y_val=y_train,
        n_components=min(args.n_components, X_train_gnn.shape[1]),
        subset_size=args.subset_size,
        random_state=args.seed,
    )

    X_screen_pca = pca.transform(X_screen_gnn)
    mean, std = gp.predict(X_screen_pca, return_std=True)

    y_best = float(np.min(y_train))
    print(f"y_best (min training label): {y_best:.4f}", flush=True)

    # --------------------------------------------------------
    # 6) Acquisition scores for MINIMIZATION
    # --------------------------------------------------------
    # greedy: lowest mean is best -> score = -mean
    score_greedy = -mean

    # UCB via LCB: mu - beta*std; smaller is better -> score = -LCB
    lcb = mean - args.beta * std
    score_ucb = -lcb

    score_ei = compute_ei(mean, std, y_best=y_best, xi=args.xi)
    score_pi = compute_pi(mean, std, y_best=y_best, xi=args.xi)

    greedy_norm = normalize(score_greedy)
    ucb_norm = normalize(score_ucb)
    ei_norm = normalize(score_ei)
    pi_norm = normalize(score_pi)

    avg_acq = np.mean(
        np.column_stack([greedy_norm, ucb_norm, ei_norm, pi_norm]),
        axis=1,
    )

    # --------------------------------------------------------
    # 7) Build output dataframe & save
    # --------------------------------------------------------
    out_df = df_screen.copy()
    out_df["mu_gnn_gp"] = mean
    out_df["sigma_gnn_gp"] = std

    out_df["score_greedy"] = score_greedy
    out_df["score_ucb"] = score_ucb
    out_df["score_ei"] = score_ei
    out_df["score_pi"] = score_pi

    out_df["score_greedy_norm"] = greedy_norm
    out_df["score_ucb_norm"] = ucb_norm
    out_df["score_ei_norm"] = ei_norm
    out_df["score_pi_norm"] = pi_norm

    out_df["avg_acq_score"] = avg_acq

    out_df = out_df.sort_values("avg_acq_score", ascending=False).reset_index(drop=True)

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved GNN+GP acquisition scores to {args.out_csv}")

    cols_show = [
        args.smiles_col_screen,
        "avg_acq_score",
        "score_greedy_norm",
        "score_ucb_norm",
        "score_ei_norm",
        "score_pi_norm",
    ]
    print("\nTop 10 molecules by avg_acq_score (GNN+GP):")
    print(out_df.head(10)[cols_show])


if __name__ == "__main__":
    main()
