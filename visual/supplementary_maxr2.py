import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")

DATASETS = ["permeability", "esol", "freesolv", "lipo"]
ACQS = ["EI", "greedy", "entropy", "novelty", "random"]

REPS = [
    ("unimol", None, "UniMol", "Transformer"),
    ("unimol", "rdkit", "UniMol+RDKit", "Transformer"),
    ("unimol", "ecfp", "UniMol+ECFP", "Transformer"),

    ("chemberta", None, "ChemBERTa", "Transformer"),
    ("chemberta", "ecfp", "ChemBERTa+ECFP", "Transformer"),
    ("chemberta", "rdkit", "ChemBERTa+RDKit", "Transformer"),

    ("AttentiveFP", None, "AttentiveFP", "GNN"),
    ("AttentiveFP", "rdkit", "AttentiveFP+RDKit", "GNN"),
    ("AttentiveFP", "ecfp", "AttentiveFP+ECFP", "GNN"),
]


# =========================================================
# PATH HELPER
# =========================================================

def build_path(dataset, rep, acq, fusion=None):
    if fusion is None:
        candidates = [
            RESULTS_DIR / f"{dataset}_{rep}_{acq}_gp/results.json",
            RESULTS_DIR / f"{dataset}_{rep}_{acq}_gp_gnn_retrain/results.json",
        ]
    else:
        candidates = [
            RESULTS_DIR / f"{dataset}_{rep}_{fusion}_{acq}_gp/results.json",
            RESULTS_DIR / f"{dataset}_{rep}_{fusion}_{acq}_gp_gnn_retrain/results.json",
        ]

    for fp in candidates:
        if fp.exists():
            return fp

    return None


# =========================================================
# METRIC EXTRACTION
# =========================================================

def extract_max_r2_values(fp):
    """
    For one results.json:
    returns one max R2_test value per seed/run.
    """
    vals = []

    if fp is None or not fp.exists():
        return vals

    try:
        with open(fp, "r") as f:
            runs = json.load(f)

        for run in runs:
            res = run.get("results", [])
            r2_vals = [
                float(rec["R2_test"])
                for rec in res
                if "R2_test" in rec and rec["R2_test"] is not None
            ]

            if r2_vals:
                vals.append(max(r2_vals))

    except Exception as e:
        print(f"[WARN] Could not read {fp}: {e}")

    return vals


def collect_rep_values(dataset, rep, fusion):
    vals = []

    for acq in ACQS:
        fp = build_path(dataset, rep, acq, fusion)
        vals.extend(extract_max_r2_values(fp))

    return np.array(vals, dtype=float)


# =========================================================
# REPORTING
# =========================================================

def summarize(values):
    if len(values) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "var": np.nan,
            "max": np.nan,
        }

    return {
        "n": len(values),
        "mean": np.mean(values),
        "median": np.median(values),
        "std": np.std(values, ddof=1) if len(values) > 1 else 0.0,
        "var": np.var(values, ddof=1) if len(values) > 1 else 0.0,
        "max": np.max(values),
    }


def print_table(rows):
    print("\n==============================================================")
    print("Maximum R2_test attained across AL iterations")
    print("Values are pooled across acquisitions and seeds")
    print("==============================================================")
    print(
        f"{'Dataset':<14} {'Representation':<22} {'Group':<12} "
        f"{'n':>5} {'Mean':>10} {'Median':>10} {'Std':>10} {'Var':>10} {'Max':>10}"
    )
    print("-" * 105)

    for row in rows:
        s = row["summary"]
        print(
            f"{row['dataset']:<14} {row['label']:<22} {row['group']:<12} "
            f"{s['n']:>5d} {s['mean']:>10.4f} {s['median']:>10.4f} "
            f"{s['std']:>10.4f} {s['var']:>10.4f} {s['max']:>10.4f}"
        )


def mann_whitney_report(name_a, vals_a, name_b, vals_b, alternative="two-sided"):
    vals_a = np.array(vals_a, dtype=float)
    vals_b = np.array(vals_b, dtype=float)

    if len(vals_a) == 0 or len(vals_b) == 0:
        print(f"\n[SKIP] {name_a} vs {name_b}: missing values")
        return

    stat, p = mannwhitneyu(vals_a, vals_b, alternative=alternative)

    print("\n--------------------------------------------------------------")
    print(f"Mann-Whitney U: {name_a} vs {name_b}")
    print("--------------------------------------------------------------")
    print(f"{name_a} n={len(vals_a)}, median={np.median(vals_a):.4f}, mean={np.mean(vals_a):.4f}")
    print(f"{name_b} n={len(vals_b)}, median={np.median(vals_b):.4f}, mean={np.mean(vals_b):.4f}")
    print(f"U statistic: {stat:.4f}")
    print(f"P-value    : {p:.12e}")


# =========================================================
# MAIN
# =========================================================

def main():
    rows = []

    transformer_all = []
    gnn_all = []

    by_label = {}

    for dataset in DATASETS:
        for rep, fusion, label, group in REPS:
            vals = collect_rep_values(dataset, rep, fusion)

            rows.append({
                "dataset": dataset,
                "label": label,
                "group": group,
                "values": vals,
                "summary": summarize(vals),
            })

            by_label.setdefault(label, []).extend(vals)

            if group == "Transformer":
                transformer_all.extend(vals)
            elif group == "GNN":
                gnn_all.extend(vals)

    print_table(rows)

    # Overall test: all Transformer variants vs all AttentiveFP/GNN variants
    mann_whitney_report(
        "Transformer variants",
        transformer_all,
        "GNN variants",
        gnn_all,
        alternative="two-sided"
    )

    # Directional test if your hypothesis is specifically GNN > Transformer
    mann_whitney_report(
        "GNN variants",
        gnn_all,
        "Transformer variants",
        transformer_all,
        alternative="greater"
    )

    # Matched-style comparisons
    comparisons = [
        ("UniMol", "AttentiveFP"),
        ("UniMol+RDKit", "AttentiveFP+RDKit"),
        ("UniMol+ECFP", "AttentiveFP+ECFP"),
        ("ChemBERTa", "AttentiveFP"),
        ("ChemBERTa+RDKit", "AttentiveFP+RDKit"),
        ("ChemBERTa+ECFP", "AttentiveFP+ECFP"),
    ]

    for a, b in comparisons:
        mann_whitney_report(
            a,
            by_label.get(a, []),
            b,
            by_label.get(b, []),
            alternative="two-sided"
        )


if __name__ == "__main__":
    main()