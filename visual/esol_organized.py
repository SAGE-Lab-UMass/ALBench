import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

DATASET = "esol"
RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/ESOL")

ACQS = ["EI", "greedy", "random"]


# =========================================================
# Grouping (same idea as permeability version)
# =========================================================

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

PREFERRED_ORDER = [
    # RDKit-like
    "rdkit", "ecfp", "maccs",
    # Transformer-like
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
    # Chemprop/GNN-like
    "chemprop", "attentivefp",
]


def rep_group(rep: str) -> str:
    r = rep.strip().lower()
    if r in TRANSFORMER_LIKE:
        return "Transformer-based"
    if r in CHEMPROP_LIKE:
        return "Chemprop/GNN-based"
    if r in RDKit_LIKE:
        return "RDKit-based"
    # fallback inference
    if any(k in r for k in ["berta", "unimol", "former", "transform"]):
        return "Transformer-based"
    if any(k in r for k in ["chemprop", "dmpnn", "attentivefp"]):
        return "Chemprop/GNN-based"
    return "RDKit-based"


def exp_group_from_reps(reps):
    # Priority: Transformer > Chemprop/GNN > RDKit
    gs = [rep_group(r) for r in reps]
    if "Transformer-based" in gs:
        return "Transformer-based"
    if "Chemprop/GNN-based" in gs:
        return "Chemprop/GNN-based"
    return "RDKit-based"


def sort_key_label(label: str):
    parts = [p.strip() for p in label.split("+")]
    scores = []
    for p in parts:
        pl = p.lower()
        if pl in PREFERRED_ORDER:
            scores.append(PREFERRED_ORDER.index(pl))
        else:
            scores.append(10_000)
    return (min(scores), label.lower())


# =========================================================
# Aggregation
# =========================================================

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


# =========================================================
# Scan results directory
# =========================================================

def scan_results():
    single = {}
    fused = {}

    # allow more reps than before (chemberta/molberta included)
    single_pat = re.compile(
        rf"{DATASET}_(\w+)_(EI|greedy|random|None)_gp"
    )

    fused_pat = re.compile(
        rf"{DATASET}_(\w+)_(\w+)_(EI|greedy|random|None)_gp"
    )

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        name = d.name

        m = fused_pat.fullmatch(name)
        if m:
            r1, r2, uq = m.group(1), m.group(2), m.group(3)
            fused.setdefault((r1, r2), {})[uq] = d / "results.json"
            continue

        m = single_pat.fullmatch(name)
        if m:
            rep, uq = m.group(1), m.group(2)
            single.setdefault((rep,), {})[uq] = d / "results.json"

    return single, fused


# =========================================================
# Plot one panel
# =========================================================

def plot_panel(ax, label, acq_map, metric):
    plotted = False

    for uq in ACQS:
        if uq not in acq_map:
            continue

        agg = aggregate(acq_map[uq], metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)
        plotted = True

    # Baseline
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
                    linewidth=1.5,
                    label="baseline",
                )
        except Exception:
            pass

    ax.set_title(label, fontsize=9)
    ax.grid(alpha=0.3)
    return plotted


# =========================================================
# Grouped grid maker (3 columns: RDKit / Transformer / Chemprop)
# =========================================================

def make_grouped_grid(items, metric, out_pdf, out_png, title):
    """
    items: list of tuples (label, acq_map, reps_tuple)
    """
    grouped = {g: [] for g in GROUPS}
    for label, acq_map, reps in items:
        g = exp_group_from_reps(reps)
        grouped[g].append((label, acq_map, reps))

    for g in GROUPS:
        grouped[g].sort(key=lambda t: sort_key_label(t[0]))

    max_rows = max(1, max(len(grouped[g]) for g in GROUPS))

    fig, axes = plt.subplots(
        nrows=max_rows,
        ncols=3,
        figsize=(4.8 * 3, 2.8 * max_rows),
        sharey=True
    )

    if max_rows == 1:
        axes = np.array([axes])

    # column headers
    for col, g in enumerate(GROUPS):
        axes[0, col].set_title(g, fontsize=12, pad=12)

    drawn_axes = []

    for col, g in enumerate(GROUPS):
        col_items = grouped[g]
        for row in range(max_rows):
            ax = axes[row, col]
            if row >= len(col_items):
                ax.axis("off")
                continue

            label, acq_map, reps = col_items[row]
            ok = plot_panel(ax, label, acq_map, metric)
            if ok:
                drawn_axes.append(ax)
                if col == 0:
                    ax.set_ylabel(metric)
            else:
                ax.axis("off")

    # Legend (grab from first drawn axis)
    if drawn_axes:
        handles, labels = drawn_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"[SAVED] {out_pdf}")
    print(f"[SAVED] {out_png}")


# =========================================================
# Combined figure (now: separate grouped plots for singles and fused)
# =========================================================

def make_combined(metric):
    single, fused = scan_results()

    # ---- Singles ----
    single_items = []
    for (rep,), acq_map in single.items():
        single_items.append((rep, acq_map, (rep,)))

    if single_items:
        out_pdf = OUT_DIR / f"combined_{DATASET}_{metric}_SINGLES_grouped.pdf"
        out_png = OUT_DIR / f"combined_{DATASET}_{metric}_SINGLES_grouped.png"
        make_grouped_grid(
            items=single_items,
            metric=metric,
            out_pdf=out_pdf,
            out_png=out_png,
            title=f"{DATASET.upper()} – {metric} (Singles)"
        )
    else:
        print(f"[SKIP] No SINGLE plots for metric={metric}")

    # ---- Fused ----
    fused_items = []
    for (r1, r2), acq_map in fused.items():
        fused_items.append((f"{r1}+{r2}", acq_map, (r1, r2)))

    if fused_items:
        out_pdf = OUT_DIR / f"combined_{DATASET}_{metric}_FUSED_grouped.pdf"
        out_png = OUT_DIR / f"combined_{DATASET}_{metric}_FUSED_grouped.png"
        make_grouped_grid(
            items=fused_items,
            metric=metric,
            out_pdf=out_pdf,
            out_png=out_png,
            title=f"{DATASET.upper()} – {metric} (Fused)"
        )
    else:
        print(f"[SKIP] No FUSED plots for metric={metric}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    metrics = [
        "R2_test",
        "retrieval_rate_test",
        "top_retrieval",
        "scaffold_retrieval",
    ]

    for metric in metrics:
        make_combined(metric)

    print("\nAll ESOL plots generated.")
