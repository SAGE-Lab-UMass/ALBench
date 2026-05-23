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

METRICS = ["R2_test", "retrieval_rate_test", "scaffold_retrieval", "top_retrieval", "RMSE_test"]

# ---- VERY BIG fonts (for large 2-row figure) ----
FONT_TITLE = 26
FONT_ROW_TITLE = 22
FONT_PANEL_TITLE = 20
FONT_AXIS_LABEL = 20
FONT_TICK = 16
FONT_LEGEND = 20
LINEWIDTH = 3.0

# ---------------------------------------------------------
# Acquisition display names + fixed colors
# ---------------------------------------------------------

ACQ_DISPLAY = {
    "EI": "Expected Improvement",
    "greedy": "Greedy",
    "random": "Random",
    "entropy": "Entropy",
    "novelty": "Diversity",
}

ACQ_COLORS = {
    "EI": "blue",
    "greedy": "orange",
    "random": "green",
    "entropy": "red",
    "novelty": "purple",
}

ACQS = ["EI", "greedy", "random", "entropy", "novelty"]

# What you want to show (exact subset + order)
# Single "rdkit" is replaced by single "ecfp"
# Fusions that used +rdkit now use +ecfp, while rdkit+ecfp is kept
SINGLE_ORDER = ["ecfp", "molformer", "Chemprop"]
FUSED_ORDER = [("rdkit", "ecfp"), ("molformer", "ecfp"), ("Chemprop", "ecfp")]

# Pretty titles
SINGLE_TITLES = {
    "ecfp": "ECFP",
    "molformer": "MolFormer",
    "Chemprop": "Chemprop"
}
FUSED_TITLES = {
    ("rdkit", "ecfp"): "RDKit + ECFP",
    ("molformer", "ecfp"): "MolFormer + ECFP",
    ("Chemprop", "ecfp"): "Chemprop + ECFP",
}


# ---------------------------------------------------------
# Pretty metric names for plots
# ---------------------------------------------------------

def pretty_metric(metric: str) -> str:
    """
    Convert metric keys like 'top_retrieval' or 'R2_test'
    into human-readable labels like 'Top retrieval' or 'R2 test'.
    """
    return metric.replace("_", " ").strip().capitalize()


# ---------------------------------------------------------
# Utility: canonicalize fusion pairs
# ---------------------------------------------------------

def canon_pair(a: str, b: str):
    """
    Treat fusions as unordered: (a,b) == (b,a).
    Canonical form is sorted case-insensitively, but preserves original strings.
    """
    return tuple(sorted([a, b], key=lambda x: x.lower()))


# ---------------------------------------------------------
# Helper: place row labels aligned to subplot rows
# ---------------------------------------------------------

def add_row_labels(fig, axes, left_pad=0.06):
    """
    Place the row labels ("Single representations", "Fused representations")
    centered on the actual axes row geometry.

    left_pad controls how far left (in figure coords) the labels are placed
    relative to the left edge of the left-most visible axes.
    """
    fig.canvas.draw()

    row0_boxes = [ax.get_position() for ax in axes[0, :] if ax.axison]
    row1_boxes = [ax.get_position() for ax in axes[1, :] if ax.axison]

    if row0_boxes:
        row0_y0 = min(b.y0 for b in row0_boxes)
        row0_y1 = max(b.y1 for b in row0_boxes)
        row0_yc = 0.5 * (row0_y0 + row0_y1)
    else:
        row0_yc = 0.75

    if row1_boxes:
        row1_y0 = min(b.y0 for b in row1_boxes)
        row1_y1 = max(b.y1 for b in row1_boxes)
        row1_yc = 0.5 * (row1_y0 + row1_y1)
    else:
        row1_yc = 0.25

    all_boxes = [ax.get_position() for ax in axes.flatten() if ax.axison]
    left_edge = min((b.x0 for b in all_boxes), default=0.1)

    x = max(left_edge - left_pad, 0.01)

    fig.text(
        x, row0_yc, "Single representations",
        rotation=90, va="center", ha="center",
        fontsize=FONT_ROW_TITLE, fontweight="bold"
    )
    fig.text(
        x, row1_yc, "Fused representations",
        rotation=90, va="center", ha="center",
        fontsize=FONT_ROW_TITLE, fontweight="bold"
    )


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
# Scan experiments (suffix-friendly, fusion order-invariant)
# ---------------------------------------------------------

def scan():
    fused, single = {}, {}

    fused_pat = re.compile(r"^permeability_(\w+)_(\w+)_(EI|greedy|random|entropy|novelty|None)_gp(?:_.+)?$")
    single_pat = re.compile(r"^permeability_(\w+)_(EI|greedy|random|entropy|novelty|None)_gp(?:_.+)?$")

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
            k = canon_pair(r1, r2)
            fused.setdefault(k, {})[uq] = fp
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

    for uq in ACQS:
        fp = acq_map.get(uq)
        if fp is None:
            continue

        agg = aggregate(fp, metric)
        if agg is None:
            continue

        x, y, ystd = agg
        #ax.plot(x, y, label=uq, linewidth=LINEWIDTH)
        
        # display_label = "diversity" if uq == "novelty" else uq

        # ax.plot(
        #     x,
        #     y,
        #     label=display_label,
        #     linewidth=LINEWIDTH
        # )

        # ax.fill_between(x, y - ystd, y + ystd, alpha=0.22)

        display_label = ACQ_DISPLAY[uq]
        color = ACQ_COLORS[uq]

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
            alpha=0.22,
            color=color
        )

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
                ax.axhline(
                    m,
                    linestyle="--",
                    color="black",
                    linewidth=LINEWIDTH,
                    #label="baseline"
                    label="Baseline"
                )
                y_bounds.extend([m, m])
        except Exception:
            pass

    if plotted:
        ax.set_title(label, fontsize=FONT_PANEL_TITLE)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="both", labelsize=FONT_TICK)
    else:
        ax.axis("off")
        ax.set_title(label, fontsize=FONT_PANEL_TITLE)

    return plotted


# ---------------------------------------------------------
# Build the requested 2-row subset figure
# ---------------------------------------------------------

def make_subset_grid(metric):
    single, fused = scan()

    single_panels = []
    for rep in SINGLE_ORDER:
        key = (rep,)
        if key in single:
            single_panels.append((SINGLE_TITLES.get(rep, rep), single[key]))
        else:
            single_panels.append((SINGLE_TITLES.get(rep, rep) + " (missing)", None))

    fused_panels = []
    for pair in FUSED_ORDER:
        canon = canon_pair(pair[0], pair[1])
        if canon in fused:
            fused_panels.append((FUSED_TITLES.get(pair, " + ".join(pair)), fused[canon]))
        else:
            fused_panels.append((FUSED_TITLES.get(pair, " + ".join(pair)) + " (missing)", None))

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(22, 12), sharey=True)

    y_bounds = []
    handles, labels = None, None

    # Row 1: Singles
    for j, (title, acq_map) in enumerate(single_panels):
        ax = axes[0, j]
        if acq_map is None:
            ax.axis("off")
            ax.set_title(title, fontsize=FONT_PANEL_TITLE)
            continue
        plot_panel(ax, title, acq_map, metric, y_bounds)
        h, l = ax.get_legend_handles_labels()
        if handles is None and h:
            handles, labels = h, l

    # Row 2: Fused
    for j, (title, acq_map) in enumerate(fused_panels):
        ax = axes[1, j]
        if acq_map is None:
            ax.axis("off")
            ax.set_title(title, fontsize=FONT_PANEL_TITLE)
            continue
        plot_panel(ax, title, acq_map, metric, y_bounds)
        h, l = ax.get_legend_handles_labels()
        if handles is None and h:
            handles, labels = h, l

    # shared Y across all 6 panels
    if y_bounds:
        y_min, y_max = float(np.nanmin(y_bounds)), float(np.nanmax(y_bounds))
        pad = 0.05 * (y_max - y_min if y_max > y_min else 1.0)
        for ax in axes.flatten():
            if ax.axison:
                ax.set_ylim(y_min - pad, y_max + pad)

    # Global Y label for metric
    fig.text(
        0.055, 0.5, pretty_metric(metric),
        rotation=90, va="center", ha="center",
        fontsize=FONT_AXIS_LABEL
    )

    if handles:
        # fig.legend(
        #     handles,
        #     labels,
        #     loc="upper center",
        #     ncol=4,
        #     fontsize=FONT_LEGEND,
        #     frameon=False,
        #     bbox_to_anchor=(0.5, 0.94)

        fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        fontsize=16,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
        columnspacing=1.4,
        handlelength=2.5,
        handletextpad=0.6
    )

        #)

    fig.text(
        0.5, 0.04, "Number of labeled compounds",
        ha="center", va="center", fontsize=FONT_AXIS_LABEL
    )

    fig.tight_layout(rect=[0.06, 0.06, 1, 0.90])
    add_row_labels(fig, axes, left_pad=0.06)

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    out_png = OUT_DIR / f"subset_permeability_{metric}_2row.png"
    out_pdf = OUT_DIR / f"subset_permeability_{metric}_2row.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {out_png}")
    print(f"[SAVED] {out_pdf}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":
    for metric in METRICS:
        make_subset_grid(metric)