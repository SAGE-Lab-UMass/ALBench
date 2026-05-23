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
    ("molformer", "rdkit", "MolFormer + RDKit"),
    ("molformer", "ecfp", "MolFormer + ECFP"),

    ("chemberta", None, "ChemBERTa"),
    ("chemberta", "rdkit", "ChemBERTa + RDKit"),
    ("chemberta", "ecfp", "ChemBERTa + ECFP"),

    ("unimol", None, "UniMol"),
    ("unimol", "rdkit", "UniMol + RDKit"),
    ("unimol", "ecfp", "UniMol + ECFP"),

    ("rdkit", None, "RDKit"),
    ("ecfp", None, "ECFP"),
    ("rdkit", "ecfp", "RDKit + ECFP"),

    ("chemprop", None, "Chemprop"),
    ("chemprop", "rdkit", "Chemprop + RDKit"),
    ("chemprop", "ecfp", "Chemprop + ECFP"),

    ("attentivefp", None, "AttentiveFP"),
    ("attentivefp", "rdkit", "AttentiveFP + RDKit"),
    ("attentivefp", "ecfp", "AttentiveFP + ECFP"),
]

COMPARISONS = [
    ("MolFormer", "Chemprop"),
    ("MolFormer + RDKit", "Chemprop + RDKit"),
    ("MolFormer + ECFP", "Chemprop + ECFP"),

    ("ChemBERTa", "AttentiveFP"),
    ("ChemBERTa + RDKit", "AttentiveFP + RDKit"),
    ("ChemBERTa + ECFP", "AttentiveFP + ECFP"),

    ("UniMol", "AttentiveFP"),
    ("UniMol + RDKit", "AttentiveFP + RDKit"),
    ("UniMol + ECFP", "AttentiveFP + ECFP"),

    ("RDKit", "Chemprop"),
    ("RDKit", "Chemprop + RDKit"),
    ("ECFP", "Chemprop + ECFP"),
    ("RDKit + ECFP", "Chemprop + RDKit"),

    ("MolFormer", "MolFormer + RDKit"),
    ("MolFormer", "MolFormer + ECFP"),
    ("ChemBERTa", "ChemBERTa + RDKit"),
    ("ChemBERTa", "ChemBERTa + ECFP"),
    ("UniMol", "UniMol + RDKit"),
    ("UniMol", "UniMol + ECFP"),
    ("Chemprop", "Chemprop + RDKit"),
    ("Chemprop", "Chemprop + ECFP"),
    ("AttentiveFP", "AttentiveFP + RDKit"),
    ("AttentiveFP", "AttentiveFP + ECFP"),
]


# =========================================================
# Helpers
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def normalize_rep_name(rep: str):
    rep = rep.lower()
    if rep in {"attentivefp", "attentivefp"}:
        return "attentivefp"
    return rep


def is_gnn_rep(rep_parts):
    rep_parts = [normalize_rep_name(x) for x in rep_parts]
    return "chemprop" in rep_parts or "attentivefp" in rep_parts


def prefer_path(old_fp, new_fp, rep_parts):
    """
    If duplicate folders exist, prefer gnn_retrain for GNN-based representations.
    Otherwise keep the first path found.
    """
    if old_fp is None:
        return new_fp

    if not is_gnn_rep(rep_parts):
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
        rep_parts = [normalize_rep_name(p) for p in parts[1:acq_idx]]

        if len(rep_parts) == 1:
            key = (dataset, (rep_parts[0],))
            single.setdefault(key, {})
            old_fp = single[key].get(acq)
            single[key][acq] = prefer_path(old_fp, fp, rep_parts)

        elif len(rep_parts) == 2:
            key = (dataset, canon_pair(rep_parts[0], rep_parts[1]))
            fused.setdefault(key, {})
            old_fp = fused[key].get(acq)
            fused[key][acq] = prefer_path(old_fp, fp, rep_parts)

    return single, fused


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

        except Exception as e:
            print(f"[WARN] Could not read {fp}: {e}")

    return vals


def get_rep_acq_map(dataset_name, rep, fusion, single_scan, fused_scan):
    rep = normalize_rep_name(rep)

    if fusion is None:
        return single_scan.get((dataset_name, (rep,)), {})

    fusion = normalize_rep_name(fusion)
    return fused_scan.get((dataset_name, canon_pair(rep, fusion)), {})


def collect_metric_values(rep, fusion, metric, single_scan, fused_scan):
    vals = []

    for ds in DATASETS:
        acq_map = get_rep_acq_map(
            dataset_name=ds,
            rep=rep,
            fusion=fusion,
            single_scan=single_scan,
            fused_scan=fused_scan,
        )

        vals.extend(get_final_metric(acq_map, metric))

    return np.array(vals, dtype=float)


# =========================================================
# Reporting
# =========================================================

def summarize_values(name, vals):
    if len(vals) == 0:
        print(f"{name:<26} n=0")
        return

    print(
        f"{name:<26} "
        f"n={len(vals):<5d} "
        f"mean={np.mean(vals):.4f} "
        f"median={np.median(vals):.4f} "
        f"std={np.std(vals, ddof=1):.4f} "
        f"var={np.var(vals, ddof=1):.4f} "
        f"min={np.min(vals):.4f} "
        f"max={np.max(vals):.4f}"
    )


def mann_whitney_report(name_a, vals_a, name_b, vals_b, alternative="two-sided"):
    if len(vals_a) == 0 or len(vals_b) == 0:
        print(f"\n[SKIP] {name_a} vs {name_b}: missing values")
        return

    stat, p_value = mannwhitneyu(vals_a, vals_b, alternative=alternative)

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

    for name_a, name_b in COMPARISONS:
        mann_whitney_report(
            name_a,
            by_label.get(name_a, np.array([])),
            name_b,
            by_label.get(name_b, np.array([])),
            alternative="two-sided",
        )

    if metric_name == "R2_test":
        directional = [
            ("Chemprop", "MolFormer"),
            ("Chemprop + RDKit", "MolFormer + RDKit"),
            ("Chemprop + ECFP", "MolFormer + ECFP"),
            ("AttentiveFP", "ChemBERTa"),
            ("AttentiveFP + RDKit", "ChemBERTa + RDKit"),
            ("AttentiveFP + ECFP", "ChemBERTa + ECFP"),
            ("AttentiveFP", "UniMol"),
            ("AttentiveFP + RDKit", "UniMol + RDKit"),
            ("AttentiveFP + ECFP", "UniMol + ECFP"),
        ]

        for better, worse in directional:
            mann_whitney_report(
                better,
                by_label.get(better, np.array([])),
                worse,
                by_label.get(worse, np.array([])),
                alternative="greater",
            )

    if metric_name == "RMSE_test":
        directional = [
            ("Chemprop", "MolFormer"),
            ("Chemprop + RDKit", "MolFormer + RDKit"),
            ("Chemprop + ECFP", "MolFormer + ECFP"),
            ("AttentiveFP", "ChemBERTa"),
            ("AttentiveFP + RDKit", "ChemBERTa + RDKit"),
            ("AttentiveFP + ECFP", "ChemBERTa + ECFP"),
            ("AttentiveFP", "UniMol"),
            ("AttentiveFP + RDKit", "UniMol + RDKit"),
            ("AttentiveFP + ECFP", "UniMol + ECFP"),
        ]

        for better, worse in directional:
            mann_whitney_report(
                better,
                by_label.get(better, np.array([])),
                worse,
                by_label.get(worse, np.array([])),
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