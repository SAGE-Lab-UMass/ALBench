import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm

from data_tools.dataset import compute_rdkit_descriptors
from model.AL_pipeline import train_gaussian_process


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


def main():
    parser = argparse.ArgumentParser(
        description="Train GP on siegrist and score Q187 library using existing AL pipeline helpers."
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
        help="External library to score.",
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
        "--n_components",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0,
        help="UCB beta (for minimization via LCB).",
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=0.01,
        help="EI/PI exploration parameter.",
    )
    parser.add_argument(
        "--subset_size",
        type=int,
        default=None,
        help="Optional subset size for GP training (passed to train_gaussian_process).",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default="./results/Q1874065_acq_scores_from_siegrist_rdkit_gp.csv",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    # 1) Load & featurize TRAIN (Siegrist) --------------------
    df_train = pd.read_csv(args.train_csv)
    smiles_train = df_train[args.smiles_col_train].astype(str).tolist()
    y_train = df_train[args.target_col].values.astype(float)

    print(f"Training rows: {len(df_train)}", flush=True)
    X_train, scaler = compute_rdkit_descriptors(smiles_train)  # uses your existing helper
    print(f"X_train shape: {X_train.shape}", flush=True)

    # 2) Load & featurize SCREEN (Q187 library) ---------------
    df_screen = pd.read_csv(args.screen_csv)
    smiles_screen = df_screen[args.smiles_col_screen].astype(str).tolist()

    print(f"Screening rows: {len(df_screen)}", flush=True)
    X_screen = compute_rdkit_descriptors(smiles_screen, scaler=scaler)
    print(f"X_screen shape: {X_screen.shape}", flush=True)

    # 3) Train GP + PCA using existing train_gaussian_process --
    # We don't really need a val set here, so we just reuse train as "val".
    gp, pca, _ = train_gaussian_process(
        X_train=X_train,
        X_val=X_train,
        y_train=y_train,
        y_val=y_train,
        n_components=min(args.n_components, X_train.shape[1]),
        subset_size=args.subset_size,
        random_state=args.seed,
    )

    X_screen_pca = pca.transform(X_screen)
    mean, std = gp.predict(X_screen_pca, return_std=True)

    y_best = float(np.min(y_train))
    print(f"y_best (min training label): {y_best:.4f}", flush=True)

    # 4) Acquisition scores for MINIMIZATION ------------------
    # greedy: lowest mean is best -> score = -mean
    score_greedy = -mean

    # UCB (actually LCB for minimization): mu - beta*std; smaller is better -> score = -LCB
    lcb = mean - args.beta * std
    score_ucb = -lcb

    score_ei = compute_ei(mean, std, y_best=y_best, xi=args.xi)
    score_pi = compute_pi(mean, std, y_best=y_best, xi=args.xi)

    # Normalize and average (model-based acquisitions only)
    greedy_norm = normalize(score_greedy)
    ucb_norm = normalize(score_ucb)
    ei_norm = normalize(score_ei)
    pi_norm = normalize(score_pi)

    avg_acq = np.mean(
        np.column_stack([greedy_norm, ucb_norm, ei_norm, pi_norm]),
        axis=1,
    )

    # 5) Build output DF & save -------------------------------
    out_df = df_screen.copy()
    out_df["mu"] = mean
    out_df["sigma"] = std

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

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    print(f"\nSaved acquisition scores to {args.out_csv}")
    cols_show = [
        args.smiles_col_screen,
        "avg_acq_score",
        "score_greedy_norm",
        "score_ucb_norm",
        "score_ei_norm",
        "score_pi_norm",
    ]
    print("\nTop 10 molecules by avg_acq_score:")
    print(out_df.head(10)[cols_show])


if __name__ == "__main__":
    main()
