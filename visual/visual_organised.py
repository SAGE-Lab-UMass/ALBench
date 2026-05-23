import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")

# ---- GLOBAL FONT SIZES (BIGGER) ----
FONT_TITLE = 22
FONT_COL_HEADER = 18
FONT_PANEL_TITLE = 16
FONT_AXIS_LABEL = 16
FONT_TICK = 14
FONT_LEGEND = 16


# ---------------------------------------------------------
# Grouping
# ---------------------------------------------------------

RDKit_LIKE = {
    "rdkit", "rdkit2d", "rdkit_2d", "rdkit2d_norm",
    "ecfp", "maccs", "morgan", "morganfp"
}

TRANSFORMER_LIKE = {
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
    "smiles", "transformer"
}

CHEMPROP_LIKE = {
    "chemprop", "dmpnn", "attentivefp", "gnn"
}

GROUPS = ["RDKit-based", "Transformer-based", "Chemprop/GNN-based"]


def rep_group(rep: str) -> str:
    r = rep.strip().lower()
    if r in TRANSFORMER_LIKE:
        return "Transformer-based"
    if r in CHEMPROP_LIKE:
        return "Chemprop/GNN-based"
    if r in RDKit_LIKE:
        return "RDKit-based"
    if any(k in r for k in ["berta", "unimol", "former", "transform"]):
        return "Transformer-based"
    if any(k in r for k in ["chemprop", "dmpnn", "attentivefp"]):
        return "Chemprop/GNN-based"
    return "RDKit-based"


def exp_group_from_reps(reps):
    gs = [rep_group(r) for r in reps]
    if "Transformer-based" in gs:
        return "Transformer-based"
    if "Chemprop/GNN-based" in gs:
        return "Chemprop/GNN-based"
    return "RDKit-based"


PREFERRED_ORDER = [
    "rdkit", "ecfp", "maccs",
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
    "chemprop", "attentivefp",
]


def sort_key_label(label: str):
    parts = [p.strip() for p in label.split("+")]
    scores = []
    for p in parts:
        pl = p.lower()
        scores.append(PREFERRED_ORDER.index(pl) if pl in PREFERRED_ORDER else 10_000)
    return (min(scores), label.lower())


# ---------------------------------------------------------
# Aggregation
# ---------------------------------------------------------

def aggregate(file_path, metric):
    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max(len(r["results"]) for r in runs)
    xs, ys, ys_std = [], [], []

    for r in range(max_round):
        n_vals, m_vals = [], []
        for run in runs:
            if len(run["results"]) > r:
                rec = run["results"][r]
                if metric in rec and rec[metric] is not None:
                    n_vals.append(rec["n_labeled"])
                    m_vals.append(rec[metric])

        if not m_vals:
            continue

        xs.append(np.mean(n_vals))
        ys.append(np.mean(m_vals))
        ys_std.append(np.std(m_vals))

    if not xs:
        return None

    xs, ys, ys_std = map(np.array, (xs, ys, ys_std))
    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order]


# ---------------------------------------------------------
# Scan experiments
# ---------------------------------------------------------

def scan():
    fused = {}
    single = {}

    fused_pat = re.compile(r"permeability_(\w+)_(\w+)_(EI|greedy|random|None)_gp")
    single_pat = re.compile(r"permeability_(\w+)_(EI|greedy|random|None)_gp")

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        name = d.name
        m = fused_pat.fullmatch(name)
        if m:
            k = (m.group(1), m.group(2))
            fused.setdefault(k, {})[m.group(3)] = d / "results.json"
            continue

        m = single_pat.fullmatch(name)
        if m:
            k = (m.group(1),)
            single.setdefault(k, {})[m.group(2)] = d / "results.json"

    return single, fused


# ---------------------------------------------------------
# Plot one panel
# ---------------------------------------------------------

def plot_panel(ax, label, acq_map, metric):
    plotted = False

    for uq in ["EI", "greedy", "random"]:
        if uq not in acq_map:
            continue

        agg = aggregate(acq_map[uq], metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq, linewidth=2.5)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.25)
        plotted = True

    if "None" in acq_map:
        try:
            with open(acq_map["None"], "r") as f:
                runs = json.load(f)

            vals = [
                run["results"][0][metric]
                for run in runs
                if run.get("results")
                and metric in run["results"][0]
                and run["results"][0][metric] is not None
            ]

            if vals:
                ax.axhline(
                    np.mean(vals),
                    linestyle="--",
                    color="black",
                    linewidth=2.5,
                    label="baseline"
                )
        except Exception:
            pass

    ax.set_title(label, fontsize=FONT_PANEL_TITLE)
    ax.tick_params(labelsize=FONT_TICK)
    ax.grid(alpha=0.3)
    return plotted


# ---------------------------------------------------------
# Grouped grid builder
# ---------------------------------------------------------

def make_grouped_grid(items, metric, outpath, title):
    grouped = {g: [] for g in GROUPS}
    for label, acq_map, reps in items:
        grouped[exp_group_from_reps(reps)].append((label, acq_map, reps))

    for g in GROUPS:
        grouped[g].sort(key=lambda t: sort_key_label(t[0]))

    max_rows = max(1, max(len(grouped[g]) for g in GROUPS))

    fig, axes = plt.subplots(
        nrows=max_rows,
        ncols=3,
        figsize=(5.5 * 3, 3.4 * max_rows),
        sharey=True
    )

    if max_rows == 1:
        axes = np.array([axes])

    for col, g in enumerate(GROUPS):
        axes[0, col].set_title(g, fontsize=FONT_COL_HEADER, pad=14)

    handles, labels = None, None

    for col, g in enumerate(GROUPS):
        for row in range(max_rows):
            ax = axes[row, col]
            if row >= len(grouped[g]):
                ax.axis("off")
                continue

            label, acq_map, reps = grouped[g][row]
            plot_panel(ax, label, acq_map, metric)

            if col == 0:
                ax.set_ylabel(metric, fontsize=FONT_AXIS_LABEL)

            h, l = ax.get_legend_handles_labels()
            if h and labels is None:
                handles, labels = h, l

    # ---- TITLE ABOVE LEGEND ----
    fig.suptitle(title, fontsize=FONT_TITLE, y=0.99)

    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=4,
            fontsize=FONT_LEGEND,
            frameon=False,
            bbox_to_anchor=(0.5, 0.955)
        )

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    fig.savefig(outpath, dpi=300)
    plt.close()
    print(f"[SAVED] {outpath}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def make_combined(metric):
    single, fused = scan()

    single_items = [(rep, acq_map, (rep,)) for (rep,), acq_map in single.items()]
    fused_items = [(f"{r1}+{r2}", acq_map, (r1, r2)) for (r1, r2), acq_map in fused.items()]

    make_grouped_grid(
        single_items,
        metric,
        OUT_DIR / f"combined_permeability_{metric}_SINGLES_grouped.png",
        f"Permeability – {metric} (Singles)"
    )

    make_grouped_grid(
        fused_items,
        metric,
        OUT_DIR / f"combined_permeability_{metric}_FUSED_grouped.png",
        f"Permeability – {metric} (Fused)"
    )


if __name__ == "__main__":
    for metric in ["R2_test", "retrieval_rate_test", "scaffold_retrieval", "top_retrieval"]:
        make_combined(metric)
