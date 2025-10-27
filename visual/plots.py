import matplotlib.pyplot as plt


def plot_r2_by_family_with_baseline(df, prefix, title, outfile, baseline_r2=None, baseline_label=None):
    """
    df: DataFrame with columns ['exp','round','R2']
    prefix: 'GP_' or 'RF_'
    baseline_r2: float or None; if provided, draws a horizontal line
    baseline_label: optional legend label for the baseline line
    """
    sub = df[df["exp"].str.startswith(prefix)].copy()
    if sub.empty:
        print(f"No experiments found for prefix {prefix}")
        return

    # Sort for consistent lines
    sub = sub.sort_values(["exp", "round"])

    plt.figure(figsize=(7.5, 5))
    for name, grp in sub.groupby("exp"):
        g = grp.dropna(subset=["R2"])
        if g.empty:
            continue
        plt.plot(g["round"], g["R2"], marker="o", linewidth=2, alpha=0.9, label=name)

    # Baseline (horizontal line)
    if baseline_r2 is not None:
        label = baseline_label if baseline_label is not None else f"Baseline (R²={baseline_r2:.3f})"
        plt.axhline(y=baseline_r2, linestyle="--", linewidth=2, alpha=0.9, label=label)

    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel("R²")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Experiment", loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.show()
    print(f"Saved figure to: {outfile}")
