import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt


def _aggregate_one_file(file_path: Path, metric_key: str):
    """
    Same as yours: aggregate across repeats by round.
    Returns x (mean n_labeled), y (mean metric), ystd (std metric), npts (#repeats contributing)
    """
    with open(file_path, "r") as f:
        all_runs = json.load(f)

    max_round = 0
    for run in all_runs:
        max_round = max(max_round, len(run["results"]))

    xs, ys, ys_std, ns = [], [], [], []

    for r in range(1, max_round + 1):
        n_labeled_vals = []
        metric_vals = []
        for run in all_runs:
            results = run["results"]
            if len(results) >= r:
                h = results[r - 1]
                if "n_labeled" in h and metric_key in h and h[metric_key] is not None:
                    n_labeled_vals.append(h["n_labeled"])
                    metric_vals.append(h[metric_key])

        if len(metric_vals) == 0:
            continue

        xs.append(float(np.mean(n_labeled_vals)))
        ys.append(float(np.mean(metric_vals)))
        ys_std.append(float(np.std(metric_vals)))
        ns.append(len(metric_vals))

    xs = np.array(xs)
    ys = np.array(ys)
    ys_std = np.array(ys_std)
    ns = np.array(ns, dtype=int)

    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order], ns[order]


def visualize_al_grid(
    panels: List[Dict[str, Any]],
    metric_key: str,
    ncols: int = 5,
    figsize: Tuple[int, int] = (22, 10),
    shared_y: bool = True,
    shared_x: bool = True,
    xlabel: str = "Number of Labeled Samples",
    ylabel: Optional[str] = None,
    suptitle: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = False,
    legend_loc: str = "upper center",
    legend_ncol: int = 3,
):
    """
    panels: list of dicts like:
      {
        "title": "AttentiveFP",
        "result_files": [...],
        "labels": [...],
        # optional:
        "baseline": 0.56,            # float baseline line for this subplot
        "baseline_label": "RF baseline"
      }
    """
    if ylabel is None:
        ylabel = metric_key

    n = len(panels)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        sharex=shared_x,
        sharey=shared_y,
        constrained_layout=False,
    )

    # axes could be 2D or 1D depending on nrows/ncols
    axes = np.array(axes).reshape(nrows, ncols)

    # We’ll build a single shared legend (like your screenshot)
    legend_handles = []
    legend_labels = []

    for i, panel in enumerate(panels):
        r = i // ncols
        c = i % ncols
        ax = axes[r, c]

        title = panel["title"]
        result_files = panel["result_files"]
        labels = panel.get("labels", [Path(p).parent.name for p in result_files])

        # Plot each curve
        for j, rf in enumerate(result_files):
            x, y, ystd, _ = _aggregate_one_file(Path(rf), metric_key)
            if len(x) == 0:
                continue

            line, = ax.plot(x, y, label=labels[j])
            ax.fill_between(x, y - ystd, y + ystd, alpha=0.25)

            # Collect handles once for global legend
            if (labels[j] not in legend_labels) and (i == 0):
                legend_handles.append(line)
                legend_labels.append(labels[j])

        
        # Optional baseline dotted line — ONLY for R2 plots
        if metric_key == "R2_test" and "baseline" in panel and panel["baseline"] is not None:
            xmin, xmax = ax.get_xlim()
            bline = ax.hlines(
                y=float(panel["baseline"]),
                xmin=xmin,
                xmax=xmax,
                linestyles="dotted",
                linewidth=2,
                label=panel.get("baseline_label", "RF baseline"),
            )

            blab = panel.get("baseline_label", "RF baseline")
            if blab not in legend_labels:
                legend_handles.append(bline)
                legend_labels.append(blab)


        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.25)

        # if metric_key == "R2_test":
        #     ax.set_ylim(-0.1, 0.65)
        
        ax.set_xlim(200, 900)

        # Only leftmost plots get y-label, only bottom plots get x-label (looks cleaner)
        if c == 0:
            ax.set_ylabel(ylabel)
        if r == nrows - 1:
            ax.set_xlabel(xlabel)

    # Turn off unused axes
    for k in range(n, nrows * ncols):
        r = k // ncols
        c = k % ncols
        axes[r, c].axis("off")

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=14)

    # Single legend on top (like your example)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="center left",
            ncol=1,
            frameon=True,
            bbox_to_anchor=(1.01, 0.5),
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    elif show:
        plt.show()

    return fig



if __name__ == "__main__":
    panels_r2 = [
        {
            "title": "rdkit",
            "result_files": [
                "./results/permeability_rdkit_EI_rf/results.json",
                "./results/permeability_rdkit_UCB_rf/results.json",
                "./results/permeability_rdkit_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.3068873479431813,
        },
        {
            "title": "ecfp",
            "result_files": [
                "./results/permeability_ecfp_EI_rf/results.json",
                "./results/permeability_ecfp_UCB_rf/results.json",
                "./results/permeability_ecfp_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.12679882696322586,
        },
        {
            "title": "Chemprop",
            "result_files": [
                "./results/permeability_Chemprop_EI_rf/results.json",
                "./results/permeability_Chemprop_UCB_rf/results.json",
                "./results/permeability_Chemprop_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.5552606323056013
        },
        {
            "title": "AttentiveFP",
            "result_files": [
                "./results/permeability_AttentiveFP_EI_rf/results.json",
                "./results/permeability_AttentiveFP_UCB_rf/results.json",
                "./results/permeability_AttentiveFP_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.568630091957741,
        },
        {
            "title": "Chemprop+rdkit",
            "result_files": [
                "./results/permeability_Chemprop_rdkit_EI_rf/results.json",
                "./results/permeability_Chemprop_rdkit_UCB_rf/results.json",
                "./results/permeability_Chemprop_rdkit_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.5013375337788141,
        },
        {
            "title": "AttentiveFP+rdkit",
            "result_files": [
                "./results/permeability_AttentiveFP_rdkit_EI_rf/results.json",
                "./results/permeability_AttentiveFP_rdkit_UCB_rf/results.json",
                "./results/permeability_AttentiveFP_rdkit_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.5762387752357605
        },

        # third row examples
        {
            "title": "Chemprop+ecfp",
            "result_files": [
                "./results/permeability_Chemprop_ecfp_EI_rf/results.json",
                "./results/permeability_Chemprop_ecfp_UCB_rf/results.json",
                "./results/permeability_Chemprop_ecfp_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.5025857285837221
        },
        {
            "title": "AttentiveFP+ecfp",
            "result_files": [
                "./results/permeability_AttentiveFP_ecfp_EI_rf/results.json",
                "./results/permeability_AttentiveFP_ecfp_UCB_rf/results.json",
                "./results/permeability_AttentiveFP_ecfp_random_rf/results.json",
            ],
            "labels": ["EI", "UCB", "random"],
            "baseline": 0.5489881846003173
        },
    ]

    visualize_al_grid(
        panels=panels_r2,
        metric_key="R2_test",
        ncols=5,  # like your screenshot
        figsize=(24, 10),
        xlabel="Number of Labeled Samples",
        ylabel=r"$R^2_{test}$",
        suptitle="Permeability: RF Active Learning (mean ± std)",
        save_path="./plots/permeability_rf_grid_R2_test.pdf",
    )

    visualize_al_grid(
        panels=panels_r2,              # same panels list, same files
        metric_key="retrieval_rate_test",
        ncols=5,
        figsize=(24, 10),
        xlabel="Number of Labeled Samples",
        ylabel="Test Retrieval Rate",
        suptitle="Permeability: Retrieval Rate (mean ± std)",
        save_path="./plots/permeability_rf_grid_retrieval_rate.pdf",
    )

    visualize_al_grid(
        panels=panels_r2,
        metric_key="top_retrieval",
        ncols=5,
        figsize=(24, 10),
        xlabel="Number of Labeled Samples",
        ylabel="Top Retrieval Rate",
        suptitle="Permeability: Top Retrieval (mean ± std)",
        save_path="./plots/permeability_rf_grid_top_retrieval.pdf",
    )

    visualize_al_grid(
        panels=panels_r2,
        metric_key="scaffold_retrieval",
        ncols=5,
        figsize=(24, 10),
        xlabel="Number of Labeled Samples",
        ylabel="Scaffold Retrieval Rate",
        suptitle="Permeability: Scaffold Retrieval (mean ± std)",
        save_path="./plots/permeability_rf_grid_scaffold_retrieval.pdf",
    )
