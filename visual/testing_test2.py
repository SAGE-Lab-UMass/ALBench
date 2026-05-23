import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Paths (MATCH your actual experiment outputs)
# =========================================================
BASE_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench")

EXP_ROOT = BASE_DIR / "experiments/chemprop_batch_sweep_cap1100"
OUT_DIR  = BASE_DIR / "plots/permeability_batch_sweep_cap1100_by_stage"

DATASET = "permeability"
REPR = "Chemprop"
MODEL = "gp"

INIT_TRAIN_SIZE = 200
BATCH_SIZES = [10, 20, 25, 40, 60]

# acquisition names must match the folder naming in your results
UQS = ["EI", "greedy", "random", "None"]  # "None" = baseline if applicable

# Metrics to plot
METRICS = ["R2_test", "retrieval_rate_test", "top_retrieval", "scaffold_retrieval"]


# =========================================================
# Helpers
# =========================================================
def results_json_path(batch_size: int, uq: str) -> Path:
    """
    Matches your observed layout:
    .../init200/batch10/results/permeability_Chemprop_EI_gp/results.json
    """
    base = EXP_ROOT / f"init{INIT_TRAIN_SIZE}" / f"batch{batch_size}" / "results"

    if uq == "None":
        # try likely baseline naming variants
        candidates = [
            base / f"{DATASET}_{REPR}_{MODEL}" / "results.json",
            base / f"{DATASET}_{REPR}_None_{MODEL}" / "results.json",
            base / f"{DATASET}_{REPR}_baseline_{MODEL}" / "results.json",
        ]
        for c in candidates:
            if c.exists():
                return c

        # last resort: first results.json anywhere under base
        hits = sorted(base.rglob("results.json"))
        return hits[0] if hits else (base / "MISSING_results.json")

    return base / f"{DATASET}_{REPR}_{uq}_{MODEL}" / "results.json"


def load_runs(fp: Path):
    """Load the list of repeats from results.json."""
    if not fp.exists():
        return None
    with open(fp, "r") as f:
        return json.load(f)


def aggregate_metric_over_stages(runs, metric: str):
    """
    runs: list of repeats; each repeat has repeat["results"] = list of dicts over stages.
    Returns:
      stages (list[int]), mean (np.array), std (np.array)
    Uses only stages that exist in ALL repeats (safe alignment).
    """
    if not runs:
        return None

    # Collect per-repeat series
    series = []
    for rep in runs:
        res_list = rep.get("results", [])
        vals = []
        for step in res_list:
            if metric in step and step[metric] is not None:
                vals.append(float(step[metric]))
            else:
                vals.append(np.nan)
        series.append(np.array(vals, dtype=float))

    # Align to common length
    min_len = min(len(s) for s in series)
    if min_len == 0:
        return None

    mat = np.stack([s[:min_len] for s in series], axis=0)  # (repeats, stages)

    # If some repeats have NaNs at some stages, drop those stages entirely
    good = ~np.any(np.isnan(mat), axis=0)
    if not np.any(good):
        return None

    mat = mat[:, good]
    stages = np.arange(min_len)[good]

    mean = np.mean(mat, axis=0)
    std = np.std(mat, axis=0)

    return stages.tolist(), mean, std


# =========================================================
# Plotting: one figure per (batch_size, metric)
# =========================================================
def plot_metric_vs_stage_for_batch(batch_size: int, metric: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    any_data = False

    for uq in UQS:
        fp = results_json_path(batch_size, uq)
        runs = load_runs(fp)
        if runs is None:
            continue

        agg = aggregate_metric_over_stages(runs, metric)
        if agg is None:
            continue

        stages, mean, std = agg
        any_data = True

        ax.errorbar(
            stages, mean, yerr=std,
            marker="o", capsize=3, linewidth=1.6,
            label=uq
        )

    if not any_data:
        print(f"[SKIP] batch={batch_size} metric={metric} (no data found)")
        plt.close(fig)
        return

    ax.set_xlabel("Active learning stage")
    ax.set_ylabel(metric)
    ax.set_title(f"{REPR} ({DATASET}, {MODEL}) — init={INIT_TRAIN_SIZE}, batch={batch_size}")
    ax.grid(alpha=0.3)
    ax.legend(title="Acquisition")

    fname = f"{REPR.lower()}_{DATASET}_init{INIT_TRAIN_SIZE}_batch{batch_size}_{metric}_vs_stage"
    fig.savefig(OUT_DIR / f"{fname}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{fname}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {fname}.pdf / .png")


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    for bs in BATCH_SIZES:
        for metric in METRICS:
            plot_metric_vs_stage_for_batch(bs, metric)

    print("\nBatch-sweep (by-stage) visualization complete.")
