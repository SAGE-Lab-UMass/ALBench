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

REPRESENTATIONS = [
    ("molformer", None, "MolFormer"),
    ("chemprop", None, "Chemprop"),
    ("rdkit", None, "RDKit"),
    ("chemprop", "rdkit", "Chemprop + RDKit"),
    ("molformer", "rdkit", "MolFormer + RDKit"),
]

COMPARISONS = [
    ("MolFormer", "Chemprop"),
    ("MolFormer + RDKit", "Chemprop + RDKit"),
    ("RDKit", "Chemprop"),
    ("RDKit", "Chemprop + RDKit"),
    ("MolFormer", "MolFormer + RDKit"),
    ("Chemprop", "Chemprop + RDKit"),
]


# =========================================================
# Helpers
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def is_chemprop_single(rep_parts):
    return len(rep_parts) == 1 and rep_parts[0].lower() == "chemprop"


def is_chemprop_rdkit_fused(rep_parts):
    return (
        len(rep_parts) == 2
        and canon_pair(rep_parts[0], rep_parts[1]) == canon_pair("chemprop", "rdkit")
    )


def prefer_path(old_fp, new_fp, rep_parts):
    """
    Prefer gnn_retrain folders only for:
    - chemprop
    - chemprop + rdkit

    Otherwise keep the first path found.
    """

    if old_fp is None:
        return new_fp

    needs_gnn_preference = (
        is_chemprop_single(rep_parts)
        or is_chemprop_rdkit_fused(rep_parts)
    )

    if not needs_gnn_preference:
        return old_fp

    old_has_gnn = "gnn_retrain" in old_fp.parent.name.lower()
    new_has_gnn = "gnn_retrain" in new_fp.parent.name.lower()

    if new_has_gnn and not old_has_gnn:
        return new_fp

    return old_fp


# =========================================================
# Scan experiment folders
# =========================================================

def scan():
    fused = {}
    single = {}

    for d in sorted(RESULTS_DIR.iterdir(), key=lambda p: p.name.lower()):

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

        # -----------------------------
        # SINGLE REPRESENTATIONS
        # -----------------------------

        if len(rep_parts) == 1:

            r1 = rep_parts[0]

            key = (dataset, (r1,))

            single.setdefault(key, {})

            old_fp = single[key].get(acq)

            single[key][acq] = prefer_path(
                old_fp,
                fp,
                rep_parts
            )

        # -----------------------------
        # FUSED REPRESENTATIONS
        # -----------------------------

        elif len(rep_parts) == 2:

            r1, r2 = rep_parts

            key = (dataset, canon_pair(r1, r2))

            fused.setdefault(key, {})

            old_fp = fused[key].get(acq)

            fused[key][acq] = prefer_path(
                old_fp,
                fp,
                rep_parts
            )

    return single, fused


# =========================================================
# Metric extraction
# =========================================================

def get_final_metric(acq_map, metric):

    vals = []

    for acq, fp in acq_map.items():

        # Skip baseline
        if acq == "None":
            continue

        try:

            with open(fp, "r") as f:
                runs = json.load(f)

            for run in runs:

                res = run.get("results", [])

                if not res:
                    continue

                # Final iteration
                last = res[-1]

                if metric in last and last[metric] is not None:
                    vals.append(float(last[metric]))

        except Exception as e:
            print(f"[WARN] Could not read {fp}: {e}")

    return vals


def get_rep_acq_map(dataset_name,
                     rep,
                     fusion,
                     single_scan,
                     fused_scan):

    if fusion is None:

        return single_scan.get(
            (dataset_name, (rep.lower(),)),
            {}
        )

    else:

        return fused_scan.get(
            (dataset_name, canon_pair(rep, fusion)),
            {}
        )


def collect_metric_values(rep,
                          fusion,
                          metric,
                          single_scan,
                          fused_scan):

    vals = []

    for ds in DATASETS:

        acq_map = get_rep_acq_map(
            dataset_name=ds,
            rep=rep,
            fusion=fusion,
            single_scan=single_scan,
            fused_scan=fused_scan,
        )

        vals.extend(
            get_final_metric(acq_map, metric)
        )

    return np.array(vals, dtype=float)


# =========================================================
# Reporting
# =========================================================

def summarize_values(name, vals):

    if len(vals) == 0:
        print(f"{name:<24} n=0")
        return

    print(
        f"{name:<24} "
        f"n={len(vals):<5d} "
        f"mean={np.mean(vals):.4f} "
        f"median={np.median(vals):.4f} "
        f"std={np.std(vals, ddof=1):.4f} "
        f"var={np.var(vals, ddof=1):.4f} "
        f"min={np.min(vals):.4f} "
        f"max={np.max(vals):.4f}"
    )


def mann_whitney_report(name_a,
                        vals_a,
                        name_b,
                        vals_b,
                        alternative="two-sided"):

    if len(vals_a) == 0 or len(vals_b) == 0:
        print(f"\n[SKIP] {name_a} vs {name_b}: missing values")
        return

    stat, p_value = mannwhitneyu(
        vals_a,
        vals_b,
        alternative=alternative,
    )

    print("\n--------------------------------------------------------------")
    print(f"Mann-Whitney U: {name_a} vs {name_b}")
    print("--------------------------------------------------------------")

    print(
        f"{name_a} n={len(vals_a)}, "
        f"mean={np.mean(vals_a):.4f}, "
        f"median={np.median(vals_a):.4f}"
    )

    print(
        f"{name_b} n={len(vals_b)}, "
        f"mean={np.mean(vals_b):.4f}, "
        f"median={np.median(vals_b):.4f}"
    )

    print(f"U statistic: {stat:.4f}")
    print(f"P-value    : {p_value:.12e}")


# =========================================================
# Main comparison logic
# =========================================================

def compare_metric(metric_name):

    single_scan, fused_scan = scan()

    by_label = {}

    print("\n==============================================================")
    print(f"Metric summary: {metric_name}")
    print("Final iteration values pooled across datasets/acquisitions/seeds")
    print("==============================================================")

    # -----------------------------------------------------
    # Collect values
    # -----------------------------------------------------

    for rep, fusion, label in REPRESENTATIONS:

        vals = collect_metric_values(
            rep=rep,
            fusion=fusion,
            metric=metric_name,
            single_scan=single_scan,
            fused_scan=fused_scan,
        )

        by_label[label] = vals

        summarize_values(label, vals)

    # -----------------------------------------------------
    # Pairwise comparisons
    # -----------------------------------------------------

    for name_a, name_b in COMPARISONS:

        mann_whitney_report(
            name_a,
            by_label[name_a],
            name_b,
            by_label[name_b],
            alternative="two-sided",
        )

    # -----------------------------------------------------
    # Directional tests
    # -----------------------------------------------------

    # Higher R2 is better
    if metric_name == "R2_test":

        mann_whitney_report(
            "Chemprop",
            by_label["Chemprop"],
            "MolFormer",
            by_label["MolFormer"],
            alternative="greater",
        )

        mann_whitney_report(
            "Chemprop + RDKit",
            by_label["Chemprop + RDKit"],
            "MolFormer + RDKit",
            by_label["MolFormer + RDKit"],
            alternative="greater",
        )

    # Lower RMSE is better
    if metric_name == "RMSE_test":

        mann_whitney_report(
            "Chemprop",
            by_label["Chemprop"],
            "MolFormer",
            by_label["MolFormer"],
            alternative="less",
        )

        mann_whitney_report(
            "Chemprop + RDKit",
            by_label["Chemprop + RDKit"],
            "MolFormer + RDKit",
            by_label["MolFormer + RDKit"],
            alternative="less",
        )


# =========================================================
# Main
# =========================================================

def main():

    compare_metric("RMSE_test")

    compare_metric("R2_test")


if __name__ == "__main__":
    main()