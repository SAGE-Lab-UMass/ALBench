import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import re

# =========================================================
# Paths
# =========================================================
RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/permeability_initbatch")

DATASET = "permeability"
REPR = "Chemprop"
MODEL = "gp"

UQS = ["EI", "greedy", "random", "None"]

# =========================================================
# Task → experiment mapping (MUST match sbatch script)
# =========================================================
TASK_MAP = {
    0:  {"init": 200, "batch": 50, "uq": "EI"},
    1:  {"init": 200, "batch": 50, "uq": "greedy"},
    2:  {"init": 200, "batch": 50, "uq": "random"},
    3:  {"init": 200, "batch": 50, "uq": "None"},
    4:  {"init": 500, "batch": 40, "uq": "EI"},
    5:  {"init": 500, "batch": 40, "uq": "greedy"},
    6:  {"init": 500, "batch": 40, "uq": "random"},
    7:  {"init": 500, "batch": 40, "uq": "None"},
    8:  {"init": 700, "batch": 25, "uq": "EI"},
    9:  {"init": 700, "batch": 25, "uq": "greedy"},
    10: {"init": 700, "batch": 25, "uq": "random"},
    11: {"init": 700, "batch": 25, "uq": "None"},
}

# =========================================================
# Helpers
# =========================================================
def parse_task_id(path: Path):
    """
    Extract task ID from directory name:
    chemprop_initbatch_jobXXXXX_taskY
    """
    m = re.search(r"_task(\d+)$", path.name)
    return int(m.group(1)) if m else None


def load_final_metric(fp, metric):
    if not fp.exists():
        return None

    with open(fp, "r") as f:
        runs = json.load(f)

    vals = []
    for run in runs:
        if run.get("results"):
            last = run["results"][-1]
            if metric in last and last[metric] is not None:
                vals.append(last[metric])

    if not vals:
        return None

    return np.mean(vals), np.std(vals)


# =========================================================
# Plotting
# =========================================================
def make_plot(metric):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for (init, batch) in sorted({(v["init"], v["batch"]) for v in TASK_MAP.values()}):
        fig, ax = plt.subplots(figsize=(7, 5))

        x = []
        y = []
        yerr = []
        labels = []

        for uq in UQS:
            vals = []

            for run_dir in RESULTS_DIR.glob("chemprop_initbatch_job*_task*"):
                task_id = parse_task_id(run_dir)
                if task_id is None or task_id not in TASK_MAP:
                    continue

                cfg = TASK_MAP[task_id]
                if cfg["init"] == init and cfg["batch"] == batch and cfg["uq"] == uq:
                    res = load_final_metric(run_dir / "results.json", metric)
                    if res is not None:
                        vals.append(res[0])  # mean over repeats

            if vals:
                x.append(len(x))
                y.append(np.mean(vals))
                yerr.append(np.std(vals))
                labels.append(uq)

        if not x:
            print(f"[SKIP] No data for init={init}, batch={batch}, metric={metric}")
            plt.close(fig)
            continue

        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(metric)
        ax.set_title(
            f"Chemprop ({DATASET}) — init={init}, batch={batch}"
        )
        ax.grid(alpha=0.3)

        fname = f"chemprop_{DATASET}_init{init}_batch{batch}_{metric}"
        fig.savefig(OUT_DIR / f"{fname}.pdf", bbox_inches="tight")
        fig.savefig(OUT_DIR / f"{fname}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"[SAVED] {fname}.pdf / .png")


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
        make_plot(metric)

    print("\nChemprop init/batch visualization complete.")
