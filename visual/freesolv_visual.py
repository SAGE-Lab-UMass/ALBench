import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

DATASET = "freesolv"
RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/freesolv")

ACQS = ["EI", "greedy", "random"]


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

    single_pat = re.compile(
        rf"{DATASET}_(rdkit|ecfp|unimol|Chemprop|AttentiveFP)_(EI|greedy|random|None)_gp"
    )

    fused_pat = re.compile(
        rf"{DATASET}_(\w+)_(\w+)_(EI|greedy|random|None)_gp"
    )

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        name = d.name

        m = single_pat.fullmatch(name)
        if m:
            rep, uq = m.group(1), m.group(2)
            single.setdefault((rep,), {})[uq] = d / "results.json"
            continue

        m = fused_pat.fullmatch(name)
        if m:
            r1, r2, uq = m.group(1), m.group(2), m.group(3)
            fused.setdefault((r1, r2), {})[uq] = d / "results.json"

    return single, fused


# =========================================================
# Plot one panel
# =========================================================

def plot_panel(ax, acq_map, metric):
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
                rec[metric]
                for run in runs
                for rec in run["results"]
                if metric in rec and rec[metric] is not None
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

    if plotted:
        ax.relim()
        ax.autoscale_view()

    ax.grid(alpha=0.3)
    return plotted


# =========================================================
# Combined figure
# =========================================================

def make_combined(metric):
    single, fused = scan_results()

    single_order = ["rdkit", "ecfp", "unimol", "Chemprop", "AttentiveFP"]
    fused_order = [
        ("rdkit", "ecfp"),
        ("rdkit", "unimol"),
        ("ecfp", "unimol"),
        ("Chemprop", "rdkit"),
        ("Chemprop", "ecfp"),
        ("AttentiveFP", "rdkit"),
        ("AttentiveFP", "ecfp"),
    ]

    panels = []

    for rep in single_order:
        if (rep,) in single:
            panels.append((rep, single[(rep,)]))

    for pair in fused_order:
        if pair in fused:
            panels.append((f"{pair[0]}+{pair[1]}", fused[pair]))

    if not panels:
        print(f"[SKIP] No plots for metric={metric}")
        return

    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), sharey=True)
    axes = axes.flatten()

    drawn_axes = []

    for ax, (label, acq_map) in zip(axes, panels):
        plotted = plot_panel(ax, acq_map, metric)
        if plotted:
            ax.set_title(label, fontsize=9)
            drawn_axes.append(ax)
        else:
            ax.axis("off")

    # Turn off unused axes
    for ax in axes[len(panels):]:
        ax.axis("off")

    # Legend
    handles, labels = drawn_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)

    fig.tight_layout(rect=[0, 0, 1, 0.92])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / f"combined_freesolv_{metric}.pdf"
    out_png = OUT_DIR / f"combined_freesolv_{metric}.png"

    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"[SAVED] {out_pdf}")
    print(f"[SAVED] {out_png}")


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

    print("\nAll FreeSolv plots generated.")
