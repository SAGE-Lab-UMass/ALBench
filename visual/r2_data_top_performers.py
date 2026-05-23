import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")

DATASETS = ["permeability", "esol", "freesolv", "lipo"]
METRICS = ["R2_test", "retrieval_rate_test", "scaffold_retrieval", "top_retrieval", "RMSE_test"]

FONT_PANEL_TITLE = 16
FONT_AXIS_LABEL = 18
FONT_TICK = 12
FONT_LEGEND = 14
FONT_ROW_LABEL = 15
LINEWIDTH = 2.5

# Columns to show
REP_PANELS = [
    {"kind": "single", "key": "rdkit", "title": "RDKit"},
    {"kind": "single", "key": "chemprop", "title": "Chemprop"},
    {"kind": "fused", "key": ("chemprop", "rdkit"), "title": "Chemprop + RDKit"},
]

ACQ_COLORS = {
    "EI": "tab:blue",
    "greedy": "tab:orange",
    "random": "tab:green",
    "entropy": "tab:red",
    "novelty": "tab:purple"
}

# =========================================================
# Metric-specific acquisition functions
# =========================================================

def metric_acqs(metric):
    if metric == "R2_test":
        return ["EI", "greedy", "random", "entropy", "novelty"]
    elif metric == "scaffold_retrieval":
        return ["random", "entropy", "novelty"]
    elif metric in {"top_retrieval", "retrieval_rate_test"}:
        return ["EI", "greedy", "random"]
    elif metric == "RMSE_test":
        return ["EI", "greedy", "random", "entropy", "novelty"]
    else:
        return ["EI", "greedy", "random", "entropy", "novelty"]


# =========================================================
# Pretty metric names
# =========================================================

def pretty_metric(metric: str) -> str:
    mapping = {
        "R2_test": r"Test $R^2$",
        "retrieval_rate_test": "Test retrieval rate",
        "scaffold_retrieval": "Scaffold retrieval",
        "top_retrieval": "Top retrieval",
        "RMSE_test": "Test RMSE",
    }
    return mapping.get(metric, metric.replace("_", " ").strip().capitalize())


def pretty_acq(acq: str) -> str:
    mapping = {
        "EI": "EI",
        "greedy": "Greedy",
        "random": "Random",
        "entropy": "Entropy",
        "novelty": "Diversity",
        "baseline": "Baseline",
    }
    return mapping.get(acq, acq)

def pretty_dataset(ds: str) -> str:
    mapping = {
        "permeability": "Permeability",
        "esol": "ESOL",
        "freesolv": "FreeSolv",
        "lipo": "Lipo",
    }
    return mapping.get(ds, ds)


# =========================================================
# Utility
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def is_chemprop_single(rep_parts):
    return len(rep_parts) == 1 and rep_parts[0].lower() == "chemprop"


def is_chemprop_rdkit_fused(rep_parts):
    if len(rep_parts) != 2:
        return False
    return canon_pair(rep_parts[0], rep_parts[1]) == canon_pair("chemprop", "rdkit")


def prefer_path_for_chemprop_only(old_fp, new_fp, rep_parts):
    """
    Keep YOUR original behavior for everything except:
      - chemprop
      - chemprop + rdkit

    For only those cases, if duplicates exist, prefer gnn_retrain.
    Otherwise keep the first one found, which matches your earlier behavior more closely.
    """
    if old_fp is None:
        return new_fp

    needs_gnn_preference = is_chemprop_single(rep_parts) or is_chemprop_rdkit_fused(rep_parts)
    if not needs_gnn_preference:
        return old_fp

    old_has_gnn = "gnn_retrain" in old_fp.parent.name.lower()
    new_has_gnn = "gnn_retrain" in new_fp.parent.name.lower()

    if new_has_gnn and not old_has_gnn:
        return new_fp

    return old_fp


# =========================================================
# Aggregate
# =========================================================

def aggregate(file_path, metric):
    if file_path is None or not file_path.exists():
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


# =========================================================
# Scan experiments robustly across datasets
# =========================================================

def scan():
    fused = {}
    single = {}

    valid_acqs = {"EI", "greedy", "random", "entropy","novelty" ,"None"}
    valid_datasets = {d.lower() for d in DATASETS}

    # deterministic order
    for d in sorted(RESULTS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir():
            continue

        fp = d / "results.json"
        if not fp.exists():
            continue

        parts = d.name.split("_")
        if len(parts) < 4:
            continue

        dataset = parts[0].lower()
        if dataset not in valid_datasets:
            continue

        acq_idx = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in valid_acqs:
                acq_idx = i
                break

        if acq_idx is None:
            continue

        acq = parts[acq_idx]
        rep_parts = [p.lower() for p in parts[1:acq_idx]]

        if len(rep_parts) == 1:
            r1 = rep_parts[0]
            key = (dataset, (r1,))
            single.setdefault(key, {})
            old_fp = single[key].get(acq)
            single[key][acq] = prefer_path_for_chemprop_only(old_fp, fp, rep_parts)

        elif len(rep_parts) == 2:
            r1, r2 = rep_parts
            key = (dataset, canon_pair(r1, r2))
            fused.setdefault(key, {})
            old_fp = fused[key].get(acq)
            fused[key][acq] = prefer_path_for_chemprop_only(old_fp, fp, rep_parts)

    return single, fused


# =========================================================
# Baseline helper
# =========================================================

def get_baseline_vals(acq_map, metric):
    base_fp = acq_map.get("None")
    if base_fp is None or not base_fp.exists():
        return None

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
            return float(np.mean(vals))
    except Exception:
        pass

    return None


# =========================================================
# Panel plotting
# =========================================================

def plot_panel(ax, title, acq_map, metric, y_bounds, acqs_to_show):
    plotted = False

    for uq in acqs_to_show:
        fp = acq_map.get(uq)
        if fp is None:
            continue

        agg = aggregate(fp, metric)
        if agg is None:
            continue

        x, y, ystd = agg
        color = ACQ_COLORS.get(uq, None)

        ax.plot(x, y, label=pretty_acq(uq), linewidth=LINEWIDTH, color=color)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.20, color=color)
        y_bounds.extend([np.nanmin(y - ystd), np.nanmax(y + ystd)])
        plotted = True

    baseline = get_baseline_vals(acq_map, metric)
    if baseline is not None:
        ax.axhline(
            baseline,
            linestyle="--",
            color="black",
            linewidth=LINEWIDTH,
            label=pretty_acq("baseline")
        )
        y_bounds.extend([baseline, baseline])

    if plotted or baseline is not None:
        ax.grid(alpha=0.3)
        ax.tick_params(axis="both", labelsize=FONT_TICK)
    else:
        ax.text(
            0.5, 0.5, "Missing",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=FONT_PANEL_TITLE
        )
        ax.tick_params(axis="both", labelsize=FONT_TICK)
        ax.grid(alpha=0.15)

    return plotted



# =========================================================
# Build dataset/representation grid
# =========================================================

def get_panel_acq_map(dataset, panel, single, fused):
    if panel["kind"] == "single":
        return single.get((dataset, (panel["key"].lower(),)))
    else:
        pair = canon_pair(panel["key"][0], panel["key"][1])
        return fused.get((dataset, pair))


def make_dataset_rep_grid(metric):
    single, fused = scan()
    acqs_to_show = metric_acqs(metric)

    n_rows = len(DATASETS)
    n_cols = len(REP_PANELS)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(5.3 * n_cols, 3.8 * n_rows),
        sharex=False,
        sharey=False
    )

    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    handles, labels = None, None

    for i, dataset in enumerate(DATASETS):
        row_bounds = []

        for j, panel in enumerate(REP_PANELS):
            ax = axes[i, j]
            acq_map = get_panel_acq_map(dataset, panel, single, fused)

            if acq_map is None:
                ax.text(
                    0.5, 0.5, "Missing",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    fontsize=FONT_PANEL_TITLE
                )
                ax.grid(alpha=0.15)
                ax.tick_params(axis="both", labelsize=FONT_TICK)
            else:
                plot_panel(ax, panel["title"], acq_map, metric, row_bounds, acqs_to_show)
                h, l = ax.get_legend_handles_labels()
                if handles is None and h:
                    handles, labels = h, l

            # column titles only on first row
            if i == 0:
                ax.set_title(panel["title"], fontsize=FONT_PANEL_TITLE)

            # show x tick labels on every row, since datasets have different x ranges
            ax.tick_params(axis="x", labelsize=FONT_TICK)

            # left-most column: dataset row labels
            if j == 0:
                ax.annotate(
                    pretty_dataset(dataset),
                    xy=(-0.28, 0.5),
                    xycoords="axes fraction",
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=FONT_ROW_LABEL,
                    fontweight="bold"
                )

        # same y-scale within each dataset row
        if row_bounds:
            y_min, y_max = float(np.nanmin(row_bounds)), float(np.nanmax(row_bounds))
            pad = 0.06 * (y_max - y_min if y_max > y_min else 1.0)
            for j in range(n_cols):
                axes[i, j].set_ylim(y_min - pad, y_max + pad)

    # bottom-row x labels only
    for j, panel in enumerate(REP_PANELS):
        axes[-1, j].set_xlabel(panel["title"], fontsize=FONT_AXIS_LABEL)

    fig.supylabel(pretty_metric(metric), fontsize=FONT_AXIS_LABEL, x=0.02)

    if handles:
        # enforce order
        desired_order = ["EI", "Greedy", "Entropy", "Diversity", "Random", "Baseline"]

        label_to_handle = {l: h for h, l in zip(handles, labels)}

        ordered_labels = [l for l in desired_order if l in label_to_handle]
        ordered_handles = [label_to_handle[l] for l in ordered_labels]

        fig.legend(
            ordered_handles,
            ordered_labels,
            loc="upper center",
            ncol=len(ordered_labels),  # 👈 force single row
            fontsize=FONT_LEGEND,
            frameon=False,
            bbox_to_anchor=(0.5, 0.98)
        )

    fig.subplots_adjust(
        left=0.11,
        right=0.98,
        top=0.90,
        bottom=0.11,
        wspace=0.22,
        hspace=0.32
    )

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    out_png = OUT_DIR / f"dataset_rep_grid_{metric}.png"
    out_pdf = OUT_DIR / f"dataset_rep_grid_{metric}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {out_png}")
    print(f"[SAVED] {out_pdf}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    for metric in METRICS:
        make_dataset_rep_grid(metric)
