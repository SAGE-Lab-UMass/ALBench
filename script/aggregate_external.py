import argparse
import os

import numpy as np
import pandas as pd


def add_rank(df: pd.DataFrame, score_col: str = "avg_acq_score", rank_col: str = "rank"):
    """
    Sort df by score_col (descending) and add an integer rank column.
    """
    df_sorted = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    df_sorted[rank_col] = np.arange(1, len(df_sorted) + 1)
    return df_sorted


def main():
    parser = argparse.ArgumentParser(
        description="Compare top compounds from GP- and GNN-based acquisition scores."
    )
    parser.add_argument(
        "--gp_csv",
        type=str,
        required=True,
        help="Path to GP-based acquisition CSV.",
    )
    parser.add_argument(
        "--gnn_csv",
        type=str,
        required=True,
        help="Path to GNN+GP acquisition CSV.",
    )
    parser.add_argument(
        "--id_col",
        type=str,
        default="SMILES",
        help="Column used to identify compounds (must exist in both CSVs).",
    )
    parser.add_argument(
        "--score_col",
        type=str,
        default="avg_acq_score",
        help="Column name for acquisition score in both CSVs.",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=100,
        help="Number of top compounds to consider from each method.",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="./results/q187_top_compound_comparison",
        help="Prefix for output CSVs.",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------------
    # 1) Load data
    # ---------------------------------------------------------------------
    print(f"Loading GP CSV from:   {args.gp_csv}")
    print(f"Loading GNN CSV from:  {args.gnn_csv}")
    df_gp = pd.read_csv(args.gp_csv)
    df_gnn = pd.read_csv(args.gnn_csv)

    # Basic checks
    for name, df in [("GP", df_gp), ("GNN", df_gnn)]:
        if args.id_col not in df.columns:
            raise ValueError(f"{name} CSV is missing id_col '{args.id_col}'")
        if args.score_col not in df.columns:
            raise ValueError(f"{name} CSV is missing score_col '{args.score_col}'")

    # ---------------------------------------------------------------------
    # 2) Rank and select top N for each method
    # ---------------------------------------------------------------------
    df_gp_ranked = add_rank(df_gp, score_col=args.score_col, rank_col="rank_gp")
    df_gnn_ranked = add_rank(df_gnn, score_col=args.score_col, rank_col="rank_gnn")

    top_gp = df_gp_ranked.head(args.top_n).copy()
    top_gnn = df_gnn_ranked.head(args.top_n).copy()

    print(f"\nTop {args.top_n} from GP: {len(top_gp)} rows")
    print(f"Top {args.top_n} from GNN: {len(top_gnn)} rows")

    # ---------------------------------------------------------------------
    # 3) Intersection of top compounds (high by both methods)
    # ---------------------------------------------------------------------
    overlap = top_gp.merge(
        top_gnn,
        on=args.id_col,
        suffixes=("_gp", "_gnn"),
        how="inner",
    )

    print(f"\nOverlap between GP top-{args.top_n} and GNN top-{args.top_n}: {len(overlap)} compounds")

    # ---------------------------------------------------------------------
    # 4) Print a small summary to stdout
    # ---------------------------------------------------------------------
    cols_show_gp = [args.id_col, args.score_col, "rank_gp"]
    cols_show_gnn = [args.id_col, args.score_col, "rank_gnn"]

    print("\n=== Top 10 by GP ===")
    print(top_gp[cols_show_gp].head(10))

    print("\n=== Top 10 by GNN ===")
    print(top_gnn[cols_show_gnn].head(10))

    if not overlap.empty:
        cols_overlap = [
            args.id_col,
            f"{args.score_col}_gp",
            "rank_gp",
            f"{args.score_col}_gnn",
            "rank_gnn",
        ]
        print("\n=== Top compounds in BOTH (showing up to 20) ===")
        print(
            overlap[cols_overlap]
            .sort_values(["rank_gp", "rank_gnn"])
            .head(20)
        )
    else:
        print("\nNo overlap found in the specified top-N sets.")

    # ---------------------------------------------------------------------
    # 5) Save CSVs
    # ---------------------------------------------------------------------
    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    top_gp.to_csv(f"{args.out_prefix}_top_gp.csv", index=False)
    top_gnn.to_csv(f"{args.out_prefix}_top_gnn.csv", index=False)
    overlap.to_csv(f"{args.out_prefix}_overlap.csv", index=False)

    print(f"\nSaved:")
    print(f"  GP top-{args.top_n}     -> {args.out_prefix}_top_gp.csv")
    print(f"  GNN top-{args.top_n}    -> {args.out_prefix}_top_gnn.csv")
    print(f"  Overlap (both methods)  -> {args.out_prefix}_overlap.csv")


if __name__ == "__main__":
    main()
