import json
import re
from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")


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
    # fallback: if unknown, try to infer by substring
    if any(k in r for k in ["berta", "unimol", "former", "transform"]):
        return "Transformer-based"
    if any(k in r for k in ["chemprop", "dmpnn", "attentivefp"]):
        return "Chemprop/GNN-based"
    return "RDKit-based"


def exp_group_from_reps(reps):
    """
    Group for an experiment key (single or fused).
    Priority: Transformer > Chemprop/GNN > RDKit
    """
    gs = [rep_group(r) for r in reps]
    if "Transformer-based" in gs:
        return "Transformer-based"
    if "Chemprop/GNN-based" in gs:
        return "Chemprop/GNN-based"
    return "RDKit-based"


# A light “preferred ordering” inside each group (optional)
PREFERRED_ORDER = [
    # RDKit-like
    "rdkit", "ecfp", "maccs",
    # Transformer-like
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
    # Chemprop/GNN-like
    "chemprop", "attentivefp",
]


def sort_key_label(label: str):
    # label could be "rep" or "rep1+rep2"
    parts = [p.strip() for p in label.split("+")]
    # score by earliest occurrence in PREFERRED_ORDER (case-insensitive)
    scores = []
    for p in parts:
        pl = p.lower()
        if pl in PREFERRED_ORDER:
            scores.append(PREFERRED_ORDER.index(pl))
        else:
            scores.append(10_000)
    return (min(scores), label.lower())


# ---------------------------------------------------------
# Aggregation
# ---------------------------------------------------------

def aggregate(file_path, metric):
    with open(file_path, "r") as f:
        runs = json.load(f)

    xs, ys, ys_std = [], [], []
    max_round = max(len(r["results"]) for r in runs)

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
        ax.plot(x, y, label=uq)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)
        plotted = True

    # baseline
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
                ax.axhline(np.mean(vals), linestyle="--", color="black", label="baseline")
        except Exception:
            pass

    ax.set_title(label, fontsize=9)
    ax.grid(alpha=0.3)
    return plotted


# ---------------------------------------------------------
# Grouped grid builder
# ---------------------------------------------------------

def make_grouped_grid(items, metric, outpath, title):
    """
    items: list of tuples (label, acq_map, reps_tuple)
    Produces a 3-column grid (RDKit / Transformer / Chemprop) with enough rows per column.
    """
    # split into 3 groups (columns)
    grouped = {g: [] for g in GROUPS}
    for label, acq_map, reps in items:
        g = exp_group_from_reps(reps)
        grouped[g].append((label, acq_map, reps))

    # sort within each group for visual stability
    for g in GROUPS:
        grouped[g].sort(key=lambda t: sort_key_label(t[0]))

    counts = [len(grouped[g]) for g in GROUPS]
    max_rows = max(1, max(counts))

    fig, axes = plt.subplots(
        nrows=max_rows,
        ncols=3,
        figsize=(4.8 * 3, 2.8 * max_rows),
        sharey=True
    )

    # If max_rows == 1, axes is 1D-ish; normalize to 2D indexing
    if max_rows == 1:
        axes = np.array([axes])

    # column headers
    for col, g in enumerate(GROUPS):
        axes[0, col].set_title(g, fontsize=12, pad=12)

    any_plotted = False

    # fill each column top-down
    for col, g in enumerate(GROUPS):
        col_items = grouped[g]
        for row in range(max_rows):
            ax = axes[row, col]
            if row >= len(col_items):
                ax.axis("off")
                continue

            label, acq_map, reps = col_items[row]
            ok = plot_panel(ax, label, acq_map, metric)
            any_plotted = any_plotted or ok

            if col == 0:
                ax.set_ylabel(metric)

    # legend from first non-empty axis
    handles, labels = None, None
    for r in range(max_rows):
        for c in range(3):
            ax = axes[r, c]
            if ax.axison:
                h, l = ax.get_legend_handles_labels()
                if h and l:
                    handles, labels = h, l
                    break
        if handles:
            break

    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=4)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    fig.savefig(outpath)
    plt.close()
    print(f"[SAVED] {outpath}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def make_combined(metric):
    single, fused = scan()

    # ---- Build SINGLE item list ----
    single_items = []
    for (rep,), acq_map in single.items():
        label = rep
        single_items.append((label, acq_map, (rep,)))

    out_single = OUT_DIR / f"combined_permeability_{metric}_SINGLES_grouped.png"
    make_grouped_grid(
        items=single_items,
        metric=metric,
        outpath=out_single,
        title=f"Permeability – {metric} (Singles)"
    )

    # ---- Build FUSED item list ----
    fused_items = []
    for (r1, r2), acq_map in fused.items():
        label = f"{r1}+{r2}"
        fused_items.append((label, acq_map, (r1, r2)))

    out_fused = OUT_DIR / f"combined_permeability_{metric}_FUSED_grouped.png"
    make_grouped_grid(
        items=fused_items,
        metric=metric,
        outpath=out_fused,
        title=f"Permeability – {metric} (Fused)"
    )


if __name__ == "__main__":
    for metric in ["R2_test", "retrieval_rate_test", "scaffold_retrieval","top_retrieval"]:
        make_combined(metric)
