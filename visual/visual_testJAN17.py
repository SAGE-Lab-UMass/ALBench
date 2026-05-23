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

METRICS = ["R2_test", "retrieval_rate_test", "scaffold_retrieval", "top_retrieval"]

# ---- BIG fonts ----
FONT_TITLE = 22
FONT_SECTION = 20          # "Singles" / "Fused"
FONT_COL_HEADER = 16       # RDKit/Transformer/GNN headers
FONT_PANEL_TITLE = 14
FONT_AXIS_LABEL = 16
FONT_TICK = 13
FONT_LEGEND = 16
LINEWIDTH = 2.5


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

PREFERRED_ORDER = [
    "rdkit", "ecfp", "maccs",
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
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
    if not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max((len(r.get("results", [])) for r in runs if r.get("results")), default=0)
    if max_round == 0:
        return None

    xs, ys, ys_std = [], [], []
    for r in range(max_round):
        n_vals, m_vals = [], []
        for run in runs:
            res = run.get("results", [])
            if len(res) > r:
                rec = res[r]
                if metric in rec and rec[metric] is not None:
                    n_vals.append(rec.get("n_labeled", np.nan))
                    m_vals.append(rec[metric])

        if not m_vals:
            continue

        xs.append(np.nanmean(n_vals))
        ys.append(np.mean(m_vals))
        ys_std.append(np.std(m_vals))

    if not xs:
        return None

    xs, ys, ys_std = map(np.array, (xs, ys, ys_std))
    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order]


# ---------------------------------------------------------
# Scan experiments (suffix-friendly)
# ---------------------------------------------------------

def scan():
    fused, single = {}, {}

    fused_pat = re.compile(r"^permeability_(\w+)_(\w+)_(EI|greedy|random|None)_gp(?:_.+)?$")
    single_pat = re.compile(r"^permeability_(\w+)_(EI|greedy|random|None)_gp(?:_.+)?$")

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        name = d.name
        fp = d / "results.json"
        if not fp.exists():
            continue

        m = fused_pat.match(name)
        if m:
            r1, r2, uq = m.group(1), m.group(2), m.group(3)
            fused.setdefault((r1, r2), {})[uq] = fp
            continue

        m = single_pat.match(name)
        if m:
            r1, uq = m.group(1), m.group(2)
            single.setdefault((r1,), {})[uq] = fp

    return single, fused


# ---------------------------------------------------------
# Panel plotting
# ---------------------------------------------------------

def plot_panel(ax, label, acq_map, metric, y_bounds):
    plotted = False

    for uq in ["EI", "greedy", "random"]:
        fp = acq_map.get(uq)
        if fp is None:
            continue

        agg = aggregate(fp, metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq, linewidth=LINEWIDTH)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.25)
        y_bounds.append(np.nanmin(y - ystd))
        y_bounds.append(np.nanmax(y + ystd))
        plotted = True

    # baseline
    base_fp = acq_map.get("None")
    if base_fp is not None and base_fp.exists():
        try:
            with open(base_fp, "r") as f:
                runs = json.load(f)

            vals = [
                run["results"][0][metric]
                for run in runs
                if run.get("results")
                and metric in run["results"][0]
                and run["results"][0][metric] is not None
            ]
            if vals:
                m = float(np.mean(vals))
                ax.axhline(m, linestyle="--", color="black", linewidth=LINEWIDTH, label="baseline")
                y_bounds.extend([m, m])
        except Exception:
            pass

    if plotted:
        ax.set_title(label, fontsize=FONT_PANEL_TITLE)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="both", labelsize=FONT_TICK)
    else:
        ax.axis("off")

    return plotted


def build_grouped_items(single, fused):
    single_items = [(rep, acq_map, (rep,)) for (rep,), acq_map in single.items()]
    fused_items = [(f"{r1}+{r2}", acq_map, (r1, r2)) for (r1, r2), acq_map in fused.items()]

    grouped_single = {g: [] for g in GROUPS}
    for label, acq_map, reps in single_items:
        grouped_single[exp_group_from_reps(reps)].append((label, acq_map, reps))

    grouped_fused = {g: [] for g in GROUPS}
    for label, acq_map, reps in fused_items:
        grouped_fused[exp_group_from_reps(reps)].append((label, acq_map, reps))

    for g in GROUPS:
        grouped_single[g].sort(key=lambda t: sort_key_label(t[0]))
        grouped_fused[g].sort(key=lambda t: sort_key_label(t[0]))

    return grouped_single, grouped_fused


# ---------------------------------------------------------
# Side-by-side grid (Singles | Fused) with ONE shared scale
# ---------------------------------------------------------

def make_side_by_side(metric):
    single, fused = scan()
    grouped_single, grouped_fused = build_grouped_items(single, fused)

    max_rows_single = max(1, max(len(grouped_single[g]) for g in GROUPS))
    max_rows_fused = max(1, max(len(grouped_fused[g]) for g in GROUPS))
    max_rows = max(max_rows_single, max_rows_fused)

    # 6 columns: 3 for Singles + 3 for Fused
    fig, axes = plt.subplots(
        nrows=max_rows,
        ncols=6,
        figsize=(5.2 * 6, 3.4 * max_rows),
        sharey=True
    )

    if max_rows == 1:
        axes = np.array([axes])

    # column headers
    # top row: label each group in each half
    for col, g in enumerate(GROUPS):
        axes[0, col].set_title(g, fontsize=FONT_COL_HEADER, pad=14)
        axes[0, col + 3].set_title(g, fontsize=FONT_COL_HEADER, pad=14)

    # add "Singles" and "Fused" section labels above the headers
    fig.text(0.25, 0.92, "Singles", ha="center", va="center", fontsize=FONT_SECTION, fontweight="bold")
    fig.text(0.75, 0.92, "Fused",   ha="center", va="center", fontsize=FONT_SECTION, fontweight="bold")

    any_plotted = False
    y_bounds = []
    handles, labels = None, None

    # ---- Fill Singles half (cols 0..2) ----
    for col, g in enumerate(GROUPS):
        col_items = grouped_single[g]
        for row in range(max_rows):
            ax = axes[row, col]
            if row >= len(col_items):
                ax.axis("off")
                continue
            label, acq_map, reps = col_items[row]
            ok = plot_panel(ax, label, acq_map, metric, y_bounds)
            any_plotted |= ok
            if col == 0 and ax.axison:
                ax.set_ylabel(metric, fontsize=FONT_AXIS_LABEL)

            if handles is None and ax.axison:
                h, l = ax.get_legend_handles_labels()
                if h:
                    handles, labels = h, l

    # ---- Fill Fused half (cols 3..5) ----
    for col, g in enumerate(GROUPS):
        col_items = grouped_fused[g]
        for row in range(max_rows):
            ax = axes[row, col + 3]
            if row >= len(col_items):
                ax.axis("off")
                continue
            label, acq_map, reps = col_items[row]
            ok = plot_panel(ax, label, acq_map, metric, y_bounds)
            any_plotted |= ok
            # no need to set ylabel again; shared y already and left side has it

            if handles is None and ax.axison:
                h, l = ax.get_legend_handles_labels()
                if h:
                    handles, labels = h, l

    # ---- Force ONE shared Y scale across ALL 6 columns ----
    if y_bounds:
        y_min, y_max = float(np.nanmin(y_bounds)), float(np.nanmax(y_bounds))
        pad = 0.05 * (y_max - y_min if y_max > y_min else 1.0)
        for ax in axes.flatten():
            if ax.axison:
                ax.set_ylim(y_min - pad, y_max + pad)

    # ---- Title ABOVE legend ----
    fig.suptitle(f"Permeability – {metric} (Singles vs Fused)", fontsize=FONT_TITLE, y=0.985)

    if handles:
        fig.legend(
            handles, labels,
            loc="upper center",
            ncol=4,
            fontsize=FONT_LEGEND,
            frameon=False,
            bbox_to_anchor=(0.5, 0.945)  # legend below title
        )

    # leave room for title + legend + section labels
    fig.tight_layout(rect=[0, 0, 1, 0.88])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    out_png = OUT_DIR / f"combined_permeability_{metric}_SINGLES_vs_FUSED_side_by_side.png"
    out_pdf = OUT_DIR / f"combined_permeability_{metric}_SINGLES_vs_FUSED_side_by_side.pdf"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    if any_plotted:
        print(f"[SAVED] {out_png}")
        print(f"[SAVED] {out_pdf}")
    else:
        print(f"[WARN] Nothing plotted for metric={metric}. Check results folders / metric keys.")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":
    for metric in METRICS:
        make_side_by_side(metric)
