import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu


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


def canon_pair(a, b):
    return tuple(sorted([a.lower(), b.lower()]))


def is_chemprop_single(rep_parts):
    return len(rep_parts) == 1 and rep_parts[0].lower() == "chemprop"


def is_chemprop_rdkit_fused(rep_parts):
    return len(rep_parts) == 2 and canon_pair(rep_parts[0], rep_parts[1]) == canon_pair("chemprop", "rdkit")


def prefer_path(old_fp, new_fp, rep_parts):
    if old_fp is None:
        return new_fp

    needs_gnn_preference = is_chemprop_single(rep_parts) or is_chemprop_rdkit_fused(rep_parts)

    if not needs_gnn_preference:
        return old_fp

    old_has_gnn = "gnn_retrain" in old_fp.parent.name.lower()
    new_has_gnn = "gnn_retrain" in new_fp.parent.name.lower()

    if new_has_gnn and not old_has_gnn:
        return new_fp

    return old_fp


def scan():
    single = {}
    fused = {}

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


def extract_max_r2_values(fp):
    vals = []

    if fp is None or not fp.exists():
        return vals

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

    return vals


def collect_values(label_key, single, fused):
    rep, fusion, label = label_key
    vals = []

    for dataset in DATASETS:
        if fusion is None:
            acq_map = single.get((dataset, (rep.lower(),)), {})
        else:
            acq_map = fused.get((dataset, canon_pair(rep, fusion)), {})

        for acq, fp in acq_map.items():
            if acq == "None":
                continue
            vals.extend(extract_max_r2_values(fp))

    return np.array(vals, dtype=float)


def summarize(name, vals):
    if len(vals) == 0:
        print(f"{name:<22} n=0")
        return

    print(
        f"{name:<22} "
        f"n={len(vals):<5d} "
        f"mean={np.mean(vals):.4f} "
        f"median={np.median(vals):.4f} "
        f"std={np.std(vals, ddof=1):.4f} "
        f"var={np.var(vals, ddof=1):.4f} "
        f"max={np.max(vals):.4f}"
    )


def compare(name_a, vals_a, name_b, vals_b, alternative="two-sided"):
    if len(vals_a) == 0 or len(vals_b) == 0:
        print(f"\n[SKIP] {name_a} vs {name_b}: missing values")
        return

    stat, p = mannwhitneyu(vals_a, vals_b, alternative=alternative)

    print("\n--------------------------------------------------------------")
    print(f"Mann-Whitney U: {name_a} vs {name_b}")
    print("--------------------------------------------------------------")
    print(f"{name_a} n={len(vals_a)}, mean={np.mean(vals_a):.4f}, median={np.median(vals_a):.4f}")
    print(f"{name_b} n={len(vals_b)}, mean={np.mean(vals_b):.4f}, median={np.median(vals_b):.4f}")
    print(f"U statistic: {stat:.4f}")
    print(f"P-value    : {p:.12e}")


def main():
    single, fused = scan()

    by_label = {}

    print("\n==============================================================")
    print("Maximum attained R2_test summary")
    print("==============================================================")

    for rep_tuple in REPRESENTATIONS:
        vals = collect_values(rep_tuple, single, fused)
        label = rep_tuple[2]
        by_label[label] = vals
        summarize(label, vals)

    comparisons = [
        ("MolFormer", "Chemprop"),
        ("MolFormer + RDKit", "Chemprop + RDKit"),
        ("RDKit", "Chemprop"),
        ("RDKit", "Chemprop + RDKit"),
        ("MolFormer", "MolFormer + RDKit"),
        ("Chemprop", "Chemprop + RDKit"),
    ]

    for a, b in comparisons:
        compare(a, by_label[a], b, by_label[b], alternative="two-sided")

    compare(
        "Chemprop",
        by_label["Chemprop"],
        "MolFormer",
        by_label["MolFormer"],
        alternative="greater"
    )

    compare(
        "Chemprop + RDKit",
        by_label["Chemprop + RDKit"],
        "MolFormer + RDKit",
        by_label["MolFormer + RDKit"],
        alternative="greater"
    )


if __name__ == "__main__":
    main()