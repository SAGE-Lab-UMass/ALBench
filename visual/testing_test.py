import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Paths (MATCH your actual experiment outputs)
# =========================================================
BASE_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench")

EXP_ROOT = BASE_DIR / "experiments/chemprop_batch_sweep_cap1100"
OUT_DIR  = BASE_DIR / "plots/permeability_batch_sweep_cap1100"

DATASET = "permeability"
REPR = "Chemprop"
MODEL = "gp"

INIT_TRAIN_SIZE = 200
BATCH_SIZES = [10, 20, 25, 40, 60]

# acquisition names must match the folder naming in your results
UQS = ["EI", "greedy", "random", "None"]  # "None" = baseline if applicable

# =========================================================
# Helpers
# =========================================================
def load_final_metric(fp: Path, metric: str):
    """
    results.json is a list of runs (repeats). Each run has run["results"] as a list over AL iterations.
    We take the last entry of each repeat and aggregate across repeats (mean ± std).
    """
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

    return float(np.mean(vals)), float(np.std(vals))


def results_json_path(batch_size: int, uq: str) -> Path:
    """
    Matches your observed layout:
    .../init200/batch10/results/permeability_Chemprop_EI_gp/results.json
    """
    base = EXP_ROOT / f"init{INIT_TRAIN_SIZE}" / f"batch{batch_size}" / "results"

    # If baseline is stored without a uq folder name, we can try a couple likely variants.
    if uq == "None":
        candidates = [
            base / f"{DATASET}_{REPR}_{MODEL}" / "results.json",              # e.g. permeability_Chemprop_gp
            base / f"{DATASET}_{REPR}_None_{MODEL}" / "results.json",         # e.g. permeability_Chemprop_None_gp
            base / f"{DATASET}_{REPR}_baseline_{MODEL}" / "results.json",     # e.g. permeability_Chemprop_baseline_gp
        ]
        for c in candidates:
            if c.exists():
                return c
        # last resort: search inside base
        hits = sorted(base.glob("**/results.json"))
        return hits[0] if hits else (base / "MISSING_results.json")

    return base / f"{DATASET}_{REPR}_{uq}_{MODEL}" / "results.json"


# =========================================================
# Plotting
# =========================================================
def make_plot(metric: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    any_data = False

    for uq in UQS:
        xs, ys, yerrs = [], [], []

        for bs in BATCH_SIZES:
            fp = results_json_path(bs, uq)
            res = load_final_metric(fp, metric)
            if res is None:
                continue

            mean, std = res
            xs.append(bs)
            ys.append(mean)
            yerrs.append(std)
            any_data = True

        if xs:
            ax.errorbar(xs, ys, yerr=yerrs, marker="o", capsize=4, label=uq)

    if not any_data:
        print(f"[SKIP] No data found for metric={metric}")
        plt.close(fig)
        return

    ax.set_xlabel("Batch size")
    ax.set_ylabel(metric)
    ax.set_title(f"{REPR} ({DATASET}, {MODEL}) — init={INIT_TRAIN_SIZE} batch sweep (cap1100)")
    ax.set_xticks(BATCH_SIZES)
    ax.grid(alpha=0.3)
    ax.legend(title="Acquisition")

    fname = f"{REPR.lower()}_{DATASET}_init{INIT_TRAIN_SIZE}_batchsweep_cap1100_{metric}"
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

    print("\nChemprop batch sweep visualization complete.")
