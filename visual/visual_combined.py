import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")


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

    fused_pat = re.compile(
        r"permeability_(\w+)_(\w+)_(EI|greedy|random|None)_gp"
    )
    single_pat = re.compile(
        r"permeability_(\w+)_(EI|greedy|random|None)_gp"
    )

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
            # vals = [
            #     rec[metric]
            #     for run in runs
            #     for rec in run["results"]
            #     if metric in rec and rec[metric] is not None
            # ]

            vals = [
                run["results"][0][metric]
                for run in runs
                if run["results"]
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
# Main
# ---------------------------------------------------------

def make_combined(metric):
    single, fused = scan()

    single_order = ["rdkit", "ecfp", "unimol", "Chemprop", "AttentiveFP"]
    fused_order = [
        ("unimol", "rdkit"),
        #("ecfp", "rdkit"),
        ("ecfp", "rdkit"),
        ("Chemprop", "rdkit"),
        ("AttentiveFP", "rdkit"),
        ("unimol", "ecfp"),
        ("Chemprop", "ecfp"),
        ("AttentiveFP", "ecfp"),
    ]

    

    ncols = 5
    nrows = 1 + 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), sharey=True)

    # --- SINGLE ---
    for i, rep in enumerate(single_order):
        ax = axes[0, i]
        plot_panel(ax, rep, single.get((rep,), {}), metric)

    axes[0, 0].set_ylabel(metric)
    #axes[0, 0].set_title("Single representations", loc="left", fontsize=11)

    # --- FUSED ---
    for i, (r1, r2) in enumerate(fused_order[:ncols]):
        plot_panel(axes[1, i], f"{r1}+{r2}", fused.get((r1, r2), {}), metric)

    for i, (r1, r2) in enumerate(fused_order[ncols:]):
        plot_panel(axes[2, i], f"{r1}+{r2}", fused.get((r1, r2), {}), metric)

    axes[1, 0].set_ylabel(metric)
    #axes[1, 0].set_title("Fused representations", loc="left", fontsize=11)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)

    #fig.suptitle(f"Permeability – {metric}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    out = OUT_DIR / f"combined_permeability_{metric}.pdf"
    fig.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    for metric in [ "R2_test"]:#, "retrieval_rate_test", "scaffold_retrieval","top_retrieval"]:
        make_combined(metric)
