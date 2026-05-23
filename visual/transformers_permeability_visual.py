import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG (TRANSFORMERS — PERMEABILITY)
# =========================================================

DATASET = "permeability"

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/permeability_transformers")

ACQS = ["EI", "greedy", "random"]

# Only the experiments you generated:
# single:  molformer, chemberta
# fused:   molformer+rdkit, molformer+ecfp, chemberta+rdkit, chemberta+ecfp
SINGLE_REPS = ["molformer", "chemberta"]
FUSED_PAIRS = [
    ("molformer", "rdkit"),
    ("molformer", "ecfp"),
    ("chemberta", "rdkit"),
    ("chemberta", "ecfp"),
]


# =========================================================
# Aggregation
# =========================================================

def aggregate(file_path, metric):
    if not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    if not runs:
        return None

    xs, ys, ys_std = [], [], []
    max_round = max(len(r.get("results", [])) for r in runs)

    for r in range(max_round):
        n_vals, m_vals = [], []
        for run in runs:
            results = run.get("results", [])
            if len(results) > r:
                rec = results[r]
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
# Scan results (NOTE: baseline folders are ..._None_gp
# but their JSON was produced by runs that OMIT --uq)
# =========================================================

def scan_results():
    single = {}
    fused = {}

    # IMPORTANT:
    # Your train.py naming uses exp_name:
    #   single: f"{dataset}_{repr_1}_{uq}_{model_type}"
    #   fused:  f"{dataset}_{repr_1}_{repr_2}_{uq}_{model_type}"
    #
    # For baseline, uq stays as default None -> folder contains "_None_gp"
    #
    # So we search for uq in: EI|greedy|random|None

    single_pat = re.compile(
        rf"{DATASET}_(molformer|chemberta)_(EI|greedy|random|None)_gp"
    )
    fused_pat = re.compile(
        rf"{DATASET}_(molformer|chemberta)_(rdkit|ecfp)_(EI|greedy|random|None)_gp"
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

    # AL curves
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

    # Baseline (folder key is "None")
    base_fp = acq_map.get("None")
    if base_fp is not None and base_fp.exists():
        try:
            with open(base_fp, "r") as f:
                runs = json.load(f)

            # Baseline (non-AL) usually has only one record per run.
            # We'll take round 0 if present.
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
                plotted = True
        except Exception:
            pass

    if plotted:
        ax.grid(alpha=0.3)
    else:
        ax.axis("off")

    return plotted


# =========================================================
# Combined plot
# =========================================================

def make_combined(metric):
    single, fused = scan_results()

    panels = []

    # singles
    for rep in SINGLE_REPS:
        if (rep,) in single:
            panels.append((rep, single[(rep,)]))

    # fused
    for (r1, r2) in FUSED_PAIRS:
        if (r1, r2) in fused:
            panels.append((f"{r1}+{r2}", fused[(r1, r2)]))

    if not panels:
        print(f"[SKIP] No transformer permeability data found for metric={metric}")
        return

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    drawn_axes = []

    for ax, (label, acq_map) in zip(axes, panels):
        if plot_panel(ax, acq_map, metric):
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("n_labeled")
            drawn_axes.append(ax)

    # turn off unused axes
    for ax in axes[len(panels):]:
        ax.axis("off")

    if drawn_axes:
        drawn_axes[0].set_ylabel(metric)

        handles, labels = drawn_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4)
        #fig.suptitle(f"{DATASET} — transformers — {metric}", fontsize=14)

        fig.tight_layout(rect=[0, 0, 1, 0.92])

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / f"combined_{DATASET}_transformers_{metric}.pdf")
        fig.savefig(OUT_DIR / f"combined_{DATASET}_transformers_{metric}.png", dpi=300)
        plt.close(fig)

        print(f"[SAVED] {OUT_DIR / f'combined_{DATASET}_transformers_{metric}.pdf'}")
    else:
        plt.close(fig)
        print(f"[SKIP] Nothing plotted for metric={metric}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    for metric in [
        "R2_test",
        "retrieval_rate_test",
        "top_retrieval",
        "scaffold_retrieval",
    ]:
        make_combined(metric)

    print("\nAll transformer permeability plots generated.")
