import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


############################################################
# ---------- HELPERS FOR AGGREGATION -----------------------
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
                if metric_key in rec:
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
# ---------- AUTO-DETECT EXPERIMENT GROUPS -----------------
############################################################

def scan_results():
    """
    Return dict:
        groups[(repr1, repr2)] = {
            "EI": path,
            "greedy": path,
            "random": path,
        }
    """
    #results_dir = Path("./results")
    results_dir = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")

    dirs = [d for d in results_dir.iterdir() if d.is_dir()]

    pattern = re.compile(
        r"permeability_(?P<repr1>[A-Za-z0-9]+)_(?P<repr2>[A-Za-z0-9]+)_(?P<acq>EI|greedy|random)_gp"
    )

    groups = {}

    for d in dirs:
        m = pattern.match(d.name)
        if not m:
            continue

        repr1 = m.group("repr1")
        repr2 = m.group("repr2")
        acq = m.group("acq")

        key = (repr1, repr2)
        if key not in groups:
            groups[key] = {}

        groups[key][acq] = d / "results.json"

    return groups


############################################################
# ---------- PLOTTING FUNCTION -----------------------------
############################################################

def plot_group(repr1, repr2, acq_to_file, metric="R2_test"):
    plt.figure(figsize=(7, 5))
    acquired_any = False

    for acq, fp in acq_to_file.items():
        if not fp.exists():
            print(f"Missing: {fp}")
            continue

        x, y, ystd = aggregate(fp, metric)
        if len(x) == 0:
            continue

        acquired_any = True
        label = f"{repr1}+{repr2}+{acq}"

        plt.plot(x, y, label=label)
        plt.fill_between(x, y - ystd, y + ystd, alpha=0.3)

    if not acquired_any:
        print(f"[SKIPPED] {repr1}+{repr2} — no valid curves")
        plt.close()
        return

    plt.title(f"AL Curves: {repr1}+{repr2} (Permeability Fused)")
    plt.xlabel("Labeled samples")
    plt.ylabel(metric)
    plt.grid(True)
    plt.legend()

    outpath = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots") / f"permeability_{repr1}_{repr2}_{metric}.pdf"
    outpath.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {outpath}")


############################################################
# --------------------------- MAIN -------------------------
############################################################

if __name__ == "__main__":
    metric = "retrieval_rate_test"

    groups = scan_results()

    print("Detected experiment groups:")
    for k in groups:
        print(" ", k, "=>", list(groups[k].keys()))

    print("\nGenerating plots...\n")

    for (repr1, repr2), acq_map in groups.items():
        plot_group(repr1, repr2, acq_map, metric)

    print("\nDone!")
