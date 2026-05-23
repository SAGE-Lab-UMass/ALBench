import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")

DATASETS = ["permeability", "esol", "freesolv", "lipo"]
VALID_ACQS = {"EI", "greedy", "random", "entropy", "novelty", "None"}


# =========================================================
# Helpers
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def scan():
    fused = {}
    single = {}

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        fp = d / "results.json"
        if not fp.exists():
            continue

        parts = d.name.split("_")
        if len(parts) < 4:
            continue

        dataset = parts[0].lower()
        if dataset not in DATASETS:
            continue

        acq_idx = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in VALID_ACQS:
                acq_idx = i
                break

        if acq_idx is None:
            continue

        acq = parts[acq_idx]
        rep_parts = [p.lower() for p in parts[1:acq_idx]]

        if len(rep_parts) == 1:
            r1 = rep_parts[0]
            single.setdefault((dataset, (r1,)), {})[acq] = fp

        elif len(rep_parts) == 2:
            r1, r2 = rep_parts
            fused.setdefault((dataset, canon_pair(r1, r2)), {})[acq] = fp

    return single, fused


def build_representation_maps(dataset_name, single_scan, fused_scan):
    rep_maps = {}

    if (dataset_name, ("molformer",)) in single_scan:
        rep_maps["molformer"] = single_scan[(dataset_name, ("molformer",))]

    if (dataset_name, ("chemprop",)) in single_scan:
        rep_maps["chemprop"] = single_scan[(dataset_name, ("chemprop",))]

    return rep_maps


# =========================================================
# Metric extraction
# =========================================================

def get_final_metric(acq_map, metric):
    vals = []

    for acq, fp in acq_map.items():
        if acq == "None":
            continue

        try:
            with open(fp, "r") as f:
                runs = json.load(f)

            for run in runs:
                res = run.get("results", [])
                if not res:
                    continue

                last = res[-1]

                if metric in last and last[metric] is not None:
                    vals.append(float(last[metric]))

        except Exception:
            continue

    return vals


def compare_metric(metric_name):
    single_scan, fused_scan = scan()

    molformer_vals = []
    gnn_vals = []

    for ds in DATASETS:
        rep_maps = build_representation_maps(ds, single_scan, fused_scan)

        if "molformer" in rep_maps:
            molformer_vals.extend(
                get_final_metric(rep_maps["molformer"], metric_name)
            )

        if "chemprop" in rep_maps:
            gnn_vals.extend(
                get_final_metric(rep_maps["chemprop"], metric_name)
            )

    molformer_vals = np.array(molformer_vals)
    gnn_vals = np.array(gnn_vals)

    if len(molformer_vals) == 0 or len(gnn_vals) == 0:
        print(f"\nNo valid values found for {metric_name}\n")
        return

    mol_median = np.median(molformer_vals)
    gnn_median = np.median(gnn_vals)

    stat, p_value = mannwhitneyu(
        molformer_vals,
        gnn_vals,
        alternative="two-sided"
    )

    print("\n========================================")
    print(f"Metric Comparison: {metric_name}")
    print("MolFormer vs GNN (Chemprop)")
    print("========================================")
    print(f"MolFormer median : {mol_median:.4f}")
    print(f"GNN median       : {gnn_median:.4f}")
    print(f"P-value          : {p_value:.12e}")
    print("========================================\n")


# =========================================================
# Main
# =========================================================

def main():
    compare_metric("RMSE_test")
    compare_metric("R2_test")


if __name__ == "__main__":
    main()