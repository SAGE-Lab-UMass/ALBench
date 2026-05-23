import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/supplementary")

OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["permeability", "esol", "freesolv", "lipo"]

BASE_REPS = [
    ("unimol", "UniMol"),
    ("chemberta", "ChemBERTa"),
    ("AttentiveFP", "AttentiveFP"),
]

FUSIONS = ["rdkit", "ecfp"]

ACQS = ["EI", "greedy", "entropy", "novelty", "random"]

METRICS = [
    "R2_test",
    "retrieval_rate_test",
    "scaffold_retrieval",
    "top_retrieval",
]

LINEWIDTH = 2.5
FONT_TITLE = 22
FONT_PANEL_TITLE = 16
FONT_AXIS = 15
FONT_TICK = 12
FONT_LEGEND = 13

# =========================================================
# FIXED ACQUISITION COLORS/STYLES
# =========================================================

ACQ_COLORS = {
    "EI": "blue",
    "greedy": "orange",
    "entropy": "red",
    "novelty": "purple",
    "random": "green",
}

ACQ_LABELS = {
    "EI": "EI",
    "greedy": "Greedy",
    "entropy": "Entropy",
    "novelty": "Diversity",
    "random": "Random",
}


# =========================================================
# AGGREGATION
# =========================================================

def aggregate(file_path, metric):
    if file_path is None or not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max(
        (len(run.get("results", [])) for run in runs if run.get("results")),
        default=0
    )

    if max_round == 0:
        return None

    xs, ys, ys_std = [], [], []

    for r in range(max_round):
        n_vals = []
        m_vals = []

        for run in runs:
            res = run.get("results", [])

            if len(res) <= r:
                continue

            rec = res[r]

            if metric not in rec or rec[metric] is None:
                continue

            n_vals.append(rec.get("n_labeled", np.nan))
            m_vals.append(rec[metric])

        if not m_vals:
            continue

        xs.append(np.nanmean(n_vals))
        ys.append(np.mean(m_vals))
        ys_std.append(np.std(m_vals))

    if not xs:
        return None

    xs = np.array(xs)
    ys = np.array(ys)
    ys_std = np.array(ys_std)

    order = np.argsort(xs)

    return xs[order], ys[order], ys_std[order]


# =========================================================
# PATH HELPER
# =========================================================

def build_path(dataset, rep, acq, fusion=None):
    """
    Finds the correct results.json file.

    Handles:
    - single representation:
        dataset_rep_acq_gp
        dataset_rep_acq_gp_gnn_retrain

    - fused representation:
        dataset_rep_fusion_acq_gp
        dataset_rep_fusion_acq_gp_gnn_retrain
    """

    if fusion is None:
        candidates = [
            RESULTS_DIR / f"{dataset}_{rep}_{acq}_gp/results.json",
            RESULTS_DIR / f"{dataset}_{rep}_{acq}_gp_gnn_retrain/results.json",
        ]
    else:
        candidates = [
            RESULTS_DIR / f"{dataset}_{rep}_{fusion}_{acq}_gp/results.json",
            RESULTS_DIR / f"{dataset}_{rep}_{fusion}_{acq}_gp_gnn_retrain/results.json",
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


# =========================================================
# PANEL PLOTTING
# =========================================================

def plot_one_panel(ax, dataset, rep, metric, fusion=None):
    plotted = False

    for acq in ACQS:
        fp = build_path(
            dataset=dataset,
            rep=rep,
            acq=acq,
            fusion=fusion
        )

        if fp is None:
            continue

        agg = aggregate(fp, metric)

        if agg is None:
            continue

        x, y, ystd = agg

        display_label = "diversity" if acq == "novelty" else acq

        display_label = ACQ_LABELS[acq]
        color = ACQ_COLORS[acq]

        ax.plot(
            x,
            y,
            label=display_label,
            linewidth=LINEWIDTH,
            color=color
        )

        ax.fill_between(
            x,
            y - ystd,
            y + ystd,
            alpha=0.20,
            color=color
        )

        plotted = True

    if not plotted:
        ax.text(
            0.5,
            0.5,
            "No data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return False

    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.set_xlabel("Number of labeled molecules", fontsize=FONT_AXIS)

    return True


# =========================================================
# FIGURE MAKER
# =========================================================

def make_representation_figure(dataset, metric, fusion):
    """
    Makes one figure per dataset, metric, and fusion type.

    Layout:
    Top row    = single representations
    Bottom row = fused representations
    Columns    = UniMol, ChemBERTa, AttentiveFP
    """

    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(BASE_REPS),
        figsize=(18, 9),
        sharey=True
    )

    any_plotted = False

    for col, (rep, rep_label) in enumerate(BASE_REPS):

        # -------------------------------------------------
        # TOP ROW: SINGLE REPRESENTATION
        # -------------------------------------------------

        ax_single = axes[0, col]

        ok_single = plot_one_panel(
            ax=ax_single,
            dataset=dataset,
            rep=rep,
            metric=metric,
            fusion=None
        )

        any_plotted = any_plotted or ok_single

        ax_single.set_title(
            rep_label,
            fontsize=FONT_PANEL_TITLE,
            fontweight="bold"
        )

        # -------------------------------------------------
        # BOTTOM ROW: FUSED REPRESENTATION
        # -------------------------------------------------

        ax_fused = axes[1, col]

        ok_fused = plot_one_panel(
            ax=ax_fused,
            dataset=dataset,
            rep=rep,
            metric=metric,
            fusion=fusion
        )

        any_plotted = any_plotted or ok_fused

        ax_fused.set_title(
            f"{rep_label} + {fusion.upper()}",
            fontsize=FONT_PANEL_TITLE,
            fontweight="bold"
        )

    # -----------------------------------------------------
    # AXIS LABELS
    # -----------------------------------------------------

    axes[0, 0].set_ylabel(
        f"Single\n{metric}",
        fontsize=FONT_AXIS
    )

    axes[1, 0].set_ylabel(
        f"Fusion\n{metric}",
        fontsize=FONT_AXIS
    )

    # -----------------------------------------------------
    # GLOBAL LEGEND
    # -----------------------------------------------------

    handles, labels = [], []

    for ax in axes.flatten():
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break

    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(ACQS),
            frameon=False,
            fontsize=FONT_LEGEND,
            bbox_to_anchor=(0.5, 0.94)
        )

    # -----------------------------------------------------
    # TITLE
    # -----------------------------------------------------

    fig.suptitle(
        f"{dataset.upper()} – {metric}: Single vs {fusion.upper()} Fusion",
        fontsize=FONT_TITLE,
        y=0.99
    )

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    out_png = OUT_DIR / f"{dataset}_{metric}_{fusion}_fusion_supplementary.png"
    out_pdf = OUT_DIR / f"{dataset}_{metric}_{fusion}_fusion_supplementary.pdf"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")

    plt.close(fig)

    if any_plotted:
        print(f"[SAVED] {out_png}")
        print(f"[SAVED] {out_pdf}")
    else:
        print(f"[WARN] Nothing plotted for dataset={dataset}, metric={metric}, fusion={fusion}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    for dataset in DATASETS:
        for metric in METRICS:
            for fusion in FUSIONS:
                make_representation_figure(
                    dataset=dataset,
                    metric=metric,
                    fusion=fusion
                )