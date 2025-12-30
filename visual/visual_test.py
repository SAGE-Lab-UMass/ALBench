import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


############################################################
# ---------------- AGGREGATION -----------------------------
############################################################

def aggregate(file_path, metric_key):
    with open(file_path, "r") as f:
        all_runs = json.load(f)

    max_round = max(len(r["results"]) for r in all_runs)
    xs, ys, ys_std = [], [], []

    for r in range(max_round):
        n_vals, m_vals = [], []
        for run in all_runs:
            if len(run["results"]) > r:
                rec = run["results"][r]
                if metric_key in rec and rec[metric_key] is not None:
                    n_vals.append(rec["n_labeled"])
                    m_vals.append(rec[metric_key])

        if len(m_vals) == 0:
            continue

        xs.append(np.mean(n_vals))
        ys.append(np.mean(m_vals))
        ys_std.append(np.std(m_vals))

    xs, ys, ys_std = map(np.array, (xs, ys, ys_std))
    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order]


############################################################
# -------- AUTO-DETECT ALL EXPERIMENTS --------------------
############################################################

def scan_results():
    """
    Returns:
      groups[key] = {
          "EI": path,
          "greedy": path,
          "random": path,
          "None": path,
      }

    key is either:
      ("rdkit",)                    # single
      ("Chemprop", "ecfp")          # fused
    """

    results_dir = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
    groups = {}

    # Patterns
    fused_pat = re.compile(
        r"permeability_(?P<r1>[A-Za-z0-9]+)_(?P<r2>[A-Za-z0-9]+)_(?P<uq>EI|greedy|random|None)_gp"
    )
    single_pat = re.compile(
        r"permeability_(?P<r1>[A-Za-z0-9]+)_(?P<uq>EI|greedy|random|None)_gp"
    )

    for d in results_dir.iterdir():
        if not d.is_dir():
            continue

        name = d.name

        m = fused_pat.fullmatch(name)
        if m:
            key = (m.group("r1"), m.group("r2"))
            uq = m.group("uq")
        else:
            m = single_pat.fullmatch(name)
            if not m:
                continue
            key = (m.group("r1"),)
            uq = m.group("uq")

        if key not in groups:
            groups[key] = {}

        groups[key][uq] = d / "results.json"

    return groups


############################################################
# ------------------- PLOTTING -----------------------------
############################################################

def plot_group(key, acq_to_file, metric):
    plt.figure(figsize=(7, 5))
    plotted_any = False

    # Plot AL curves
    for uq in ["EI", "greedy", "random"]:
        if uq not in acq_to_file:
            continue

        fp = acq_to_file[uq]
        if not fp.exists():
            continue

        x, y, ystd = aggregate(fp, metric)
        if len(x) == 0:
            continue

        plotted_any = True
        plt.plot(x, y, label=uq)
        plt.fill_between(x, y - ystd, y + ystd, alpha=0.3)

    # Plot baseline
    if "None" in acq_to_file and acq_to_file["None"].exists():
        x, y, _ = aggregate(acq_to_file["None"], metric)
        if len(y) > 0:
            baseline = float(np.mean(y))
            plt.axhline(baseline, linestyle="--", color="black", label="baseline")
            plotted_any = True

    if not plotted_any:
        plt.close()
        return

    # Title / labels
    if len(key) == 1:
        title = f"AL Curves: {key[0]} (Permeability)"
        fname = f"permeability_{key[0]}_{metric}.pdf"
    else:
        title = f"AL Curves: {key[0]} + {key[1]} (Permeability FUSED)"
        fname = f"permeability_{key[0]}_{key[1]}_{metric}.pdf"

    plt.title(title)
    plt.xlabel("Labeled samples")
    plt.ylabel(metric)
    plt.grid(True)
    plt.legend()

    outdir = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")
    outdir.mkdir(exist_ok=True, parents=True)
    outpath = outdir / fname
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()

    print(f"[SAVED] {outpath}")


############################################################
# ----------------------- MAIN -----------------------------
############################################################

if __name__ == "__main__":
    metric = "scaffold_retrieval"   #  R2_test, RMSE_test, retrieval_rate_test, top_retrieval, scaffold_retrieval

    groups = scan_results()

    print("Detected experiment groups:")
    for k, v in groups.items():
        print(" ", k, "=>", sorted(v.keys()))

    print("\nGenerating plots...\n")

    for key, acq_map in groups.items():
        plot_group(key, acq_map, metric)

    print("\nDone!")
