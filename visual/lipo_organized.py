import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

DATASET = "lipo"
RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/lipo")

ACQS = ["EI", "greedy", "random"]

# ---- Font sizes (tweak here) ----
FONT_TITLE = 16          # overall figure title
FONT_COL_HEADER = 13     # column headers (RDKit/Transformer/GNN)
FONT_PANEL_TITLE = 11    # each small panel title
FONT_AX_LABEL = 12       # y-axis label
FONT_TICK = 11           # tick labels
FONT_LEGEND = 11         # legend text

# Representation families
RDKit_LIKE = {"rdkit", "rdkit2d", "rdkit_2d", "rdkit2d_norm", "ecfp", "maccs", "morgan", "morganfp"}
TRANSFORMER_LIKE = {"unimol", "chemberta", "molberta", "molformer", "chemformer", "smiles", "transformer"}
GNN_LIKE = {"chemprop", "dmpnn", "attentivefp", "gnn"}

GROUPS = ["RDKit-based", "Transformer-based", "Chemprop/GNN-based"]

# Preferred ordering within plots (case-insensitive)
PREFERRED_ORDER = [
    # RDKit-like
    "rdkit", "ecfp", "maccs",
    # Transformer-like
    "unimol", "chemberta", "molberta", "molformer", "chemformer",
    # GNN-like
    "chemprop", "attentivefp",
]


# =========================================================
# Helpers
# =========================================================

def rep_group(rep: str) -> str:
    r = rep.strip().lower()
    if r in TRANSFORMER_LIKE:
        return "Transformer-based"
    if r in GNN_LIKE:
        return "Chemprop/GNN-based"
    if r in RDKit_LIKE:
        return "RDKit-based"

    if any(k in r for k in ["berta", "unimol", "former", "transform"]):
        return "Transformer-based"
    if any(k in r for k in ["chemprop", "dmpnn", "attentivefp"]):
        return "Chemprop/GNN-based"
    return "RDKit-based"


def exp_group_from_reps(reps) -> str:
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
    if not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max((len(r.get("results", [])) for r in runs), default=0)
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


# =========================================================
# Scan results (suffix-friendly)
# =========================================================

def scan_results():
    single = {}
    fused = {}

    single_pat = re.compile(rf"^{DATASET}_(\w+)_(EI|greedy|random|None)_gp(?:_.+)?$")
    fused_pat = re.compile(rf"^{DATASET}_(\w+)_(\w+)_(EI|greedy|random|None)_gp(?:_.+)?$")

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
            rep, uq = m.group(1), m.group(2)
            single.setdefault((rep,), {})[uq] = fp

    return single, fused


# =========================================================
# Plot one panel
# =========================================================

def plot_panel(ax, label, acq_map, metric):
    plotted = False

    for uq in ACQS:
        fp = acq_map.get(uq)
        if fp is None or not fp.exists():
            continue

        agg = aggregate(fp, metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)
        plotted = True

    # baseline
    base_fp = acq_map.get("None")
    if base_fp is not None and base_fp.exists():
        try:
            with open(base_fp, "r") as f:
                runs = json.load(f)

            vals = []
            for run in runs:
                res = run.get("results", [])
                if res and metric in res[0] and res[0][metric] is not None:
                    vals.append(res[0][metric])

            if vals:
                ax.axhline(np.mean(vals), linestyle="--", color="black", linewidth=1.5, label="baseline")
                plotted = True
        except Exception:
            pass

    if plotted:
        ax.set_title(label, fontsize=FONT_PANEL_TITLE)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="both", labelsize=FONT_TICK)
    else:
        ax.axis("off")

    return plotted


# =========================================================
# Grouped grid builder (Singles vs Fused separate outputs)
# =========================================================

def make_grouped_grid(items, metric, outpath_prefix, title_prefix):
    grouped = {g: [] for g in GROUPS}
    for label, acq_map, reps in items:
        g = exp_group_from_reps(reps)
        grouped[g].append((label, acq_map, reps))

    for g in GROUPS:
        grouped[g].sort(key=lambda t: sort_key_label(t[0]))

    counts = [len(grouped[g]) for g in GROUPS]
    max_rows = max(1, max(counts))

    fig, axes = plt.subplots(
        nrows=max_rows,
        ncols=3,
        figsize=(4.8 * 3, 2.9 * max_rows),
        sharey=True
    )

    if max_rows == 1:
        axes = np.array([axes])

    # column headers
    for col, g in enumerate(GROUPS):
        axes[0, col].set_title(g, fontsize=FONT_COL_HEADER, pad=10)

    any_plotted = False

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

            if col == 0 and ax.axison:
                ax.set_ylabel(metric, fontsize=FONT_AX_LABEL)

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

    # ---- Title ABOVE legend ----
    fig.suptitle(title_prefix, fontsize=FONT_TITLE, y=0.99)

    if handles:
        fig.legend(
            handles, labels,
            loc="upper center",
            ncol=4,
            fontsize=FONT_LEGEND,
            frameon=False,
            bbox_to_anchor=(0.5, 0.955)  # legend below title
        )

    # Reserve space for title + legend
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    pdf_path = OUT_DIR / f"{outpath_prefix}.pdf"
    png_path = OUT_DIR / f"{outpath_prefix}.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if any_plotted:
        print(f"[SAVED] {pdf_path}")
        print(f"[SAVED] {png_path}")
    else:
        print(f"[WARN] Nothing plotted for {title_prefix}. Check scan_results() and metric keys.")


# =========================================================
# Main
# =========================================================

def make_combined(metric):
    single, fused = scan_results()

    single_items = [(rep, acq_map, (rep,)) for (rep,), acq_map in single.items()]
    fused_items = [(f"{r1}+{r2}", acq_map, (r1, r2)) for (r1, r2), acq_map in fused.items()]

    make_grouped_grid(
        items=single_items,
        metric=metric,
        outpath_prefix=f"combined_{DATASET}_{metric}_SINGLES_grouped",
        title_prefix=f"{DATASET.upper()} – {metric} (Singles)"
    )

    make_grouped_grid(
        items=fused_items,
        metric=metric,
        outpath_prefix=f"combined_{DATASET}_{metric}_FUSED_grouped",
        title_prefix=f"{DATASET.upper()} – {metric} (Fused)"
    )


if __name__ == "__main__":
    for metric in ["R2_test", "retrieval_rate_test", "top_retrieval", "scaffold_retrieval"]:
        make_combined(metric)

    print("\nAll Lipo plots generated.")
