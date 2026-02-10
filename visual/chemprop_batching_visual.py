import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# PATHS
# =========================================================

CHEMPROP_ROOT = Path(
    "/work/pi_annagreen_umass_edu/nelson/ALBench/experiments/chemprop_inits"
)
OUT_DIR = Path(
    "/work/pi_annagreen_umass_edu/nelson/ALBench/plots"
)


# =========================================================
# AGGREGATION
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
# SCAN RESULTS (BY INIT)
# =========================================================

def scan_by_init():
    """
    Returns:
        data[init][("Chemprop",)][uq] = path/to/results.json
    """
    data = {}

    single_pat = re.compile(
        r"permeability_(\w+)_(EI|greedy|random|None)_gp"
    )

    for init_dir in CHEMPROP_ROOT.iterdir():
        if not init_dir.is_dir():
            continue

        results_dir = init_dir / "results"
        if not results_dir.exists():
            continue

        single = {}

        for d in results_dir.iterdir():
            if not d.is_dir():
                continue

            m = single_pat.fullmatch(d.name)
            if not m:
                continue

            rep = m.group(1)     # Chemprop
            uq = m.group(2)      # EI / greedy / random / None
            single.setdefault((rep,), {})[uq] = d / "results.json"

        if single:
            data[init_dir.name] = single

    return data


# =========================================================
# PLOT ONE PANEL
# =========================================================

def plot_panel(ax, acq_map, metric, title):
    for uq in ["EI", "greedy", "random"]:
        if uq not in acq_map:
            continue

        agg = aggregate(acq_map[uq], metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)

    # baseline
    if "None" in acq_map:
        with open(acq_map["None"], "r") as f:
            runs = json.load(f)

        vals = [
            run["results"][0][metric]
            for run in runs
            if run["results"]
            and metric in run["results"][0]
            and run["results"][0][metric] is not None
        ]

        if vals:
            ax.axhline(
                np.mean(vals),
                linestyle="--",
                color="black",
                label="baseline"
            )

    ax.set_title(title)
    ax.grid(alpha=0.3)


# =========================================================
# MAIN FIGURE
# =========================================================

def make_chemprop_by_init(metric):
    data = scan_by_init()
    inits = sorted(data.keys())  # init200, init500, init700

    nrows = len(inits)
    fig, axes = plt.subplots(
        nrows, 1,
        figsize=(6, 3 * nrows),
        sharey=True
    )

    if nrows == 1:
        axes = [axes]

    for ax, init in zip(axes, inits):
        plot_panel(
            ax,
            acq_map=data[init].get(("Chemprop",), {}),
            metric=metric,
            title=f"Chemprop ({init})"
        )
        ax.set_ylabel(metric)

    axes[-1].set_xlabel("Number of labeled samples")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)

    fig.tight_layout(rect=[0, 0, 1, 0.92])

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    out = OUT_DIR / f"chemprop_by_init_{metric}.pdf"
    fig.savefig(out)
    plt.close()
    print(f"[SAVED] {out}")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    for metric in ["scaffold_retrieval", "top_retrieval", "retrieval_rate_test"]:
        make_chemprop_by_init(metric)
