import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# PATHS
# =========================================================

CHEMPROP_ROOT = Path(
    "/work/pi_annagreen_umass_edu/nelson/ALBench/experiments/chemprop_batch_sweep"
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
# SCAN RESULTS (BY INIT, THEN BATCH)
# =========================================================

def scan_by_init_and_batch():
    """
    Expected structure:
      CHEMPROP_ROOT/
        init200/
          batch10/
            results/
              permeability_Chemprop_EI_gp/
                results.json
              permeability_Chemprop_None_gp/
                results.json
          batch20/
            results/...

    Returns:
      data[init][batch][("Chemprop",)][uq] = path/to/results.json
    """
    data = {}

    single_pat = re.compile(r"permeability_(\w+)_(EI|greedy|random|None)_gp")

    for init_dir in CHEMPROP_ROOT.iterdir():
        if not init_dir.is_dir():
            continue
        if not init_dir.name.startswith("init"):
            continue

        init_key = init_dir.name  # e.g. init200
        data[init_key] = {}

        for batch_dir in init_dir.iterdir():
            if not batch_dir.is_dir():
                continue
            if not batch_dir.name.startswith("batch"):
                continue

            # parse batch size number
            try:
                batch_size = int(batch_dir.name.replace("batch", ""))
            except ValueError:
                continue

            results_dir = batch_dir / "results"
            if not results_dir.exists():
                continue

            single = {}
            for d in results_dir.iterdir():
                if not d.is_dir():
                    continue

                m = single_pat.fullmatch(d.name)
                if not m:
                    continue

                rep = m.group(1)  # Chemprop
                uq = m.group(2)   # EI / greedy / random / None
                single.setdefault((rep,), {})[uq] = d / "results.json"

            if single:
                data[init_key][batch_size] = single

        # drop empty init keys
        if not data[init_key]:
            data.pop(init_key, None)

    return data


# =========================================================
# PLOT ONE PANEL
# =========================================================

def plot_panel(ax, acq_map, metric, title):
    plotted_any = False

    for uq in ["EI", "greedy", "random"]:
        if uq not in acq_map:
            continue

        agg = aggregate(acq_map[uq], metric)
        if agg is None:
            continue

        x, y, ystd = agg
        ax.plot(x, y, label=uq)
        ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)
        plotted_any = True

    # baseline (None)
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
                plotted_any = True
        except Exception:
            pass

    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    return plotted_any


# =========================================================
# MAIN FIGURE
# =========================================================

def make_chemprop_batch_sweep(metric):
    data = scan_by_init_and_batch()
    if not data:
        print(f"[WARN] No results found under {CHEMPROP_ROOT}")
        return

    OUT_DIR.mkdir(exist_ok=True, parents=True)

    for init_key in sorted(data.keys()):
        batch_map = data[init_key]
        batch_sizes = sorted(batch_map.keys())

        n = len(batch_sizes)
        ncols = min(4, n)              # up to 4 columns
        nrows = int(np.ceil(n / ncols))

        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(4 * ncols, 3 * nrows),
            sharey=True
        )

        # normalize axes to 2D array
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = np.array([axes])
        elif ncols == 1:
            axes = np.array([[ax] for ax in axes])

        # plot each batch panel
        for idx, bs in enumerate(batch_sizes):
            r, c = divmod(idx, ncols)
            ax = axes[r, c]

            acq_map = batch_map[bs].get(("Chemprop",), {})
            plot_panel(
                ax,
                acq_map=acq_map,
                metric=metric,
                title=f"{init_key} | batch={bs}"
            )

            if c == 0:
                ax.set_ylabel(metric)
            if r == nrows - 1:
                ax.set_xlabel("Number of labeled samples")

        # turn off unused axes
        for idx in range(n, nrows * ncols):
            r, c = divmod(idx, ncols)
            axes[r, c].axis("off")

        # legend (grab from first axis that has labels)
        handles, labels = None, None
        for ax in axes.flatten():
            h, l = ax.get_legend_handles_labels()
            if l:
                handles, labels = h, l
                break
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=4)

        fig.tight_layout(rect=[0, 0, 1, 0.92])

        out = OUT_DIR / f"chemprop_batch_sweep_{init_key}_{metric}.pdf"
        fig.savefig(out)
        plt.close()
        print(f"[SAVED] {out}")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    for metric in ["R2_test"]:
        make_chemprop_batch_sweep(metric)
