import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")

METRIC = "R2_test"

# Rows = datasets
DATASETS = ["permeability", "esol", "freesolv", "lipo"]

# Columns = acquisition functions
ACQS = ["EI", "greedy", "entropy", "novelty", "random"]

# Stability settings
STABILITY_TOL = 0.015
STABLE_WINDOW = 3
MIN_TAIL_FRAC = 0.80

# Representation order for plotting
# PLOT_ITEMS = [
#     ("rdkit", "single", "RDKit"),
#     ("rdkit_ecfp", "fused", "RDKit + ECFP"),
#     ("molformer", "single", "MolFormer"),
#     ("molformer_rdkit", "fused", "MolFormer + RDKit"),
#     ("chemprop", "single", "Chemprop"),
#     ("chemprop_rdkit", "fused", "Chemprop + RDKit"),
# ]

PLOT_ITEMS = [
    ("rdkit", "single", "RDKit"),
    ("molformer", "single", "MolFormer"),
    ("molformer_rdkit", "fused", "MolFormer + RDKit"),
    ("chemprop", "single", "Chemprop"),
    ("chemprop_rdkit", "fused", "Chemprop + RDKit"),
]

# Pairing for x-layout: keep model and fused form adjacent
# GROUP_KEYS = [
#     ["rdkit", "rdkit_ecfp"],
#     ["molformer", "molformer_rdkit"],
#     ["chemprop", "chemprop_rdkit"],
# ]

GROUP_KEYS = [
    ["rdkit"],
    ["molformer", "molformer_rdkit"],
    ["chemprop", "chemprop_rdkit"],
]

# Fonts
FONT_SUPTITLE = 24
FONT_TITLE = 16
FONT_AXIS = 18
FONT_TICK = 13
FONT_ANNOT = 8
FONT_LEGEND = 13
FONT_ROW = 16
FONT_MISSING = 12

# Bar layout
BAR_WIDTH = 0.9
WITHIN_GROUP_GAP = 0.0
BETWEEN_GROUP_GAP = 1.3

# Bar style: colored + patterned
SINGLE_FACE = "#AFC6E9"   # light blue
FUSED_FACE = "#F6C48F"    # light orange
EDGECOLOR = "black"
HATCH_SINGLE = ""
HATCH_FUSED = "///"

SAVE_TXT_SUMMARY = True


# =========================================================
# Helpers
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def pretty_acq_name(acq: str):
    mapping = {
        "entropy": "Entropy",
        "EI": "EI",
        "greedy": "Greedy",
        "random": "Random",
        "novelty": "Diversity"
    }
    return mapping.get(acq, acq)


def pretty_dataset_name(ds: str):
    mapping = {
        "permeability": "Permeability",
        "esol": "ESOL",
        "freesolv": "FreeSolv",
        "lipo": "Lipo",
    }
    return mapping.get(ds, ds)


# =========================================================
# Scan experiments once
# =========================================================

def scan():
    fused = {}
    single = {}

    valid_acqs = {"EI", "greedy", "random", "entropy", "novelty", "None"}
    valid_datasets = {"permeability", "esol", "freesolv", "lipo"}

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
        if dataset not in valid_datasets:
            continue

        acq_idx = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in valid_acqs:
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


# =========================================================
# Aggregate mean/std over seeds
# =========================================================

def aggregate(file_path, metric):
    if file_path is None or not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max(
        (len(r.get("results", [])) for r in runs if r.get("results")),
        default=0
    )
    if max_round == 0:
        return None

    xs, ys, ys_std = [], [], []

    for r in range(max_round):
        xvals, yvals = [], []
        for run in runs:
            res = run.get("results", [])
            if len(res) > r and metric in res[r] and res[r][metric] is not None:
                xvals.append(res[r].get("n_labeled", np.nan))
                yvals.append(res[r][metric])

        if not yvals:
            continue

        xs.append(np.nanmean(xvals))
        ys.append(np.mean(yvals))
        ys_std.append(np.std(yvals))

    if not xs:
        return None

    xs = np.array(xs)
    ys = np.array(ys)
    ys_std = np.array(ys_std)

    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order]


def get_baseline_mean(acq_map, metric):
    base_fp = acq_map.get("None")
    if base_fp is None or not base_fp.exists():
        return None

    try:
        with open(base_fp, "r") as f:
            runs = json.load(f)

        vals = []
        for run in runs:
            res = run.get("results", [])
            if res and metric in res[0] and res[0][metric] is not None:
                vals.append(res[0][metric])

        if not vals:
            return None

        return float(np.mean(vals))
    except Exception:
        return None


# =========================================================
# Find earliest stable point near baseline
# =========================================================

def find_stable_point(x, y, baseline, tol=0.015, stable_window=3, min_tail_frac=0.80):
    if baseline is None or len(y) == 0:
        return None

    n = len(y)
    diff = np.abs(y - baseline)
    final_n_labeled = float(x[-1]) if len(x) > 0 else np.nan

    for i in range(n):
        if diff[i] > tol:
            continue

        j = min(n, i + stable_window)
        local_window_ok = np.all(diff[i:j] <= tol)
        tail_frac = np.mean(diff[i:] <= tol) if i < n else 0.0

        if local_window_ok and tail_frac >= min_tail_frac:
            pct_of_final = 100.0 * float(x[i]) / final_n_labeled if final_n_labeled > 0 else np.nan
            return {
                "idx": i,
                "n_labeled": float(x[i]),
                "pct_of_final_budget": pct_of_final,
                "final_n_labeled": final_n_labeled,
                "metric_value": float(y[i]),
                "baseline": float(baseline),
                "abs_diff": float(diff[i]),
                "mode": "stable_hit",
            }

    start = max(0, int(np.floor(2 * n / 3)))
    sub_idx = int(np.argmin(diff[start:]))
    i = start + sub_idx
    pct_of_final = 100.0 * float(x[i]) / final_n_labeled if final_n_labeled > 0 else np.nan

    return {
        "idx": i,
        "n_labeled": float(x[i]),
        "pct_of_final_budget": pct_of_final,
        "final_n_labeled": final_n_labeled,
        "metric_value": float(y[i]),
        "baseline": float(baseline),
        "abs_diff": float(diff[i]),
        "mode": "fallback_closest_in_final_third",
    }


# =========================================================
# Build map from plot keys to experiment maps
# =========================================================

def build_representation_maps(dataset_name, single_scan, fused_scan):
    rep_maps = {}

    # singles
    if (dataset_name, ("rdkit",)) in single_scan:
        rep_maps["rdkit"] = single_scan[(dataset_name, ("rdkit",))]
    if (dataset_name, ("molformer",)) in single_scan:
        rep_maps["molformer"] = single_scan[(dataset_name, ("molformer",))]
    if (dataset_name, ("chemprop",)) in single_scan:
        rep_maps["chemprop"] = single_scan[(dataset_name, ("chemprop",))]

    # fused
    rdkit_ecfp_key = (dataset_name, canon_pair("rdkit", "ecfp"))
    molformer_rdkit_key = (dataset_name, canon_pair("molformer", "rdkit"))
    chemprop_rdkit_key = (dataset_name, canon_pair("chemprop", "rdkit"))

    if rdkit_ecfp_key in fused_scan:
        rep_maps["rdkit_ecfp"] = fused_scan[rdkit_ecfp_key]
    if molformer_rdkit_key in fused_scan:
        rep_maps["molformer_rdkit"] = fused_scan[molformer_rdkit_key]
    if chemprop_rdkit_key in fused_scan:
        rep_maps["chemprop_rdkit"] = fused_scan[chemprop_rdkit_key]

    return rep_maps


# =========================================================
# Collect values for one dataset + one acquisition function
# =========================================================

def collect_bar_values_for_dataset_acq(dataset_name, acq_name, single_scan, fused_scan):
    rep_maps = build_representation_maps(dataset_name, single_scan, fused_scan)
    rows = []

    for rep_key, rep_type, label in PLOT_ITEMS:
        acq_map = rep_maps.get(rep_key)

        if acq_map is None:
            rows.append({
                "rep_key": rep_key,
                "label": label,
                "type": rep_type,
                "bar_value": np.nan,
                "n_labeled_at_stable": np.nan,
                "pct_of_final_budget": np.nan,
                "final_n_labeled": np.nan,
                "baseline": np.nan,
                "mode": "missing",
            })
            continue

        curve_fp = acq_map.get(acq_name)
        baseline = get_baseline_mean(acq_map, METRIC)
        agg = aggregate(curve_fp, METRIC) if curve_fp is not None else None

        if agg is None or baseline is None:
            rows.append({
                "rep_key": rep_key,
                "label": label,
                "type": rep_type,
                "bar_value": np.nan,
                "n_labeled_at_stable": np.nan,
                "pct_of_final_budget": np.nan,
                "final_n_labeled": np.nan,
                "baseline": baseline if baseline is not None else np.nan,
                "mode": "missing_curve_or_baseline",
            })
            continue

        x, y, _ = agg
        stable = find_stable_point(
            x, y, baseline,
            tol=STABILITY_TOL,
            stable_window=STABLE_WINDOW,
            min_tail_frac=MIN_TAIL_FRAC
        )

        rows.append({
            "rep_key": rep_key,
            "label": label,
            "type": rep_type,
            "bar_value": stable["metric_value"],
            "n_labeled_at_stable": stable["n_labeled"],
            "pct_of_final_budget": stable["pct_of_final_budget"],
            "final_n_labeled": stable["final_n_labeled"],
            "baseline": stable["baseline"],
            "mode": stable["mode"],
        })

    return rows


# =========================================================
# X positions
# =========================================================

def compute_positions():
    pos = {}
    current_x = 0.0

    for keys in GROUP_KEYS:
        for key in keys:
            pos[key] = current_x
            current_x += BAR_WIDTH + WITHIN_GROUP_GAP
        current_x += BETWEEN_GROUP_GAP

    return pos


# =========================================================
# Plot one panel
# =========================================================

def plot_one_panel(ax, rows, pos_map, show_xticks=False):
    xs = []
    heights = []
    labels = []
    facecolors = []
    hatches = []
    annotate_text = []

    for row in rows:
        key = row["rep_key"]
        xs.append(pos_map[key])
        heights.append(row["bar_value"])
        labels.append(row["label"])

        if row["type"] == "single":
            facecolors.append(SINGLE_FACE)
            hatches.append(HATCH_SINGLE)
        else:
            facecolors.append(FUSED_FACE)
            hatches.append(HATCH_FUSED)

        # if np.isnan(row["pct_of_final_budget"]):
        #     annotate_text.append("missing")
        # else:
        #     annotate_text.append(f"{row['pct_of_final_budget']:.0f}%")
        annotate_text.append("")

    bars = ax.bar(
        xs,
        heights,
        width=BAR_WIDTH,
        color=facecolors,
        edgecolor=EDGECOLOR,
        linewidth=1.2
    )

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    finite_vals = [h for h in heights if not np.isnan(h)]
    if finite_vals:
        y_min = min(finite_vals)
        y_max = max(finite_vals)
        y_pad = 0.04 * (y_max - y_min if y_max > y_min else 1.0)
    else:
        y_pad = 0.02

    for bar, txt, h in zip(bars, annotate_text, heights):
        if np.isnan(h):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + y_pad,
            txt,
            ha="center",
            va="bottom",
            fontsize=FONT_ANNOT+1,
            fontweight ="bold"
        )

    if show_xticks:
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=FONT_TICK)
    else:
        ax.set_xticks(xs)
        ax.set_xticklabels([])

    ax.tick_params(axis="y", labelsize=FONT_TICK)
    ax.grid(axis="y", alpha=0.3)

    if len(finite_vals) == 0:
        ax.text(
            0.5, 0.5, "No matching runs",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=FONT_MISSING, color="gray"
        )

    return np.array([v for v in heights if not np.isnan(v)], dtype=float)


# =========================================================
# Main plot
# =========================================================

def make_dataset_by_acq_grid():
    single_scan, fused_scan = scan()
    pos_map = compute_positions()

    # collect all rows first
    all_panel_rows = {}
    dataset_row_values = {ds: [] for ds in DATASETS}

    for ds in DATASETS:
        for acq in ACQS:
            rows = collect_bar_values_for_dataset_acq(ds, acq, single_scan, fused_scan)
            all_panel_rows[(ds, acq)] = rows

            vals = [r["bar_value"] for r in rows if not np.isnan(r["bar_value"])]
            dataset_row_values[ds].extend(vals)

    # quick debug print
    print("\n=== Detected rows per dataset / acquisition ===")
    for ds in DATASETS:
        for acq in ACQS:
            rows = all_panel_rows[(ds, acq)]
            n_present = sum(not np.isnan(r["bar_value"]) for r in rows)
            print(f"{ds:12s} | {acq:8s} | {n_present} / {len(rows)} bars found")
    print()

    fig, axes = plt.subplots(
        nrows=len(DATASETS),
        ncols=len(ACQS),
        figsize=(22, 18),
        sharey=False
    )

    for i, ds in enumerate(DATASETS):
        row_vals = np.array(dataset_row_values[ds], dtype=float)

        # per-dataset row scaling
        if row_vals.size > 0:
            row_ymin = np.nanmin(row_vals)
            row_ymax = np.nanmax(row_vals)
            row_pad = 0.15 * (row_ymax - row_ymin if row_ymax > row_ymin else 1.0)
            row_ylim = (row_ymin - row_pad, row_ymax + row_pad)
        else:
            row_ylim = None

        for j, acq in enumerate(ACQS):
            ax = axes[i, j]
            rows = all_panel_rows[(ds, acq)]
            show_xticks = (i == len(DATASETS) - 1)

            plot_one_panel(
                ax=ax,
                rows=rows,
                pos_map=pos_map,
                show_xticks=show_xticks
            )

            if row_ylim is not None:
                ax.set_ylim(*row_ylim)

            if i == 0:
                ax.set_title(pretty_acq_name(acq), fontsize=FONT_TITLE, pad=14)

            if j == 0:
                ax.annotate(
                    pretty_dataset_name(ds),
                    xy=(-0.22, 0.5),
                    xycoords="axes fraction",
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=FONT_ROW,
                    fontweight="bold"
                )

    fig.supylabel(r"Test $R^2$", fontsize=FONT_AXIS, x=0.015)
    fig.supxlabel("Representation", fontsize=FONT_AXIS, y=0.05)

    legend_handles = [
        Patch(facecolor=SINGLE_FACE, edgecolor="black", hatch=HATCH_SINGLE, label="Single"),
        Patch(facecolor=FUSED_FACE, edgecolor="black", hatch=HATCH_FUSED, label="Fused"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND,
        bbox_to_anchor=(0.5, 0.985)
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.92,
        bottom=0.12,
        wspace=0.30,
        hspace=0.22
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_png = OUT_DIR / f"dataset_by_acq_baseline_stabilization_{METRIC}_row_scaled.png"
    out_pdf = OUT_DIR / f"dataset_by_acq_baseline_stabilization_{METRIC}_row_scaled.pdf"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {out_png}")
    print(f"[SAVED] {out_pdf}")

    if SAVE_TXT_SUMMARY:
        summary_fp = OUT_DIR / f"dataset_by_acq_baseline_stabilization_{METRIC}_row_scaled_summary.txt"
        with open(summary_fp, "w") as f:
            f.write(f"METRIC = {METRIC}\n")
            f.write(f"STABILITY_TOL = {STABILITY_TOL}\n")
            f.write(f"STABLE_WINDOW = {STABLE_WINDOW}\n")
            f.write(f"MIN_TAIL_FRAC = {MIN_TAIL_FRAC}\n\n")

            for ds in DATASETS:
                f.write(f"==================== {pretty_dataset_name(ds)} ====================\n")
                for acq in ACQS:
                    f.write(f"--- {pretty_acq_name(acq)} ---\n")
                    for row in all_panel_rows[(ds, acq)]:
                        f.write(
                            f"{row['label']}: "
                            f"bar_value={row['bar_value']}, "
                            f"n_labeled_at_stable={row['n_labeled_at_stable']}, "
                            f"pct_of_final_budget={row['pct_of_final_budget']}, "
                            f"final_n_labeled={row['final_n_labeled']}, "
                            f"baseline={row['baseline']}, "
                            f"mode={row['mode']}\n"
                        )
                    f.write("\n")
                f.write("\n")

        print(f"[SAVED] {summary_fp}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    make_dataset_by_acq_grid()