import json
import re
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

# Order of subplot panels
ACQS = ["entropy", "EI", "greedy", "random"]

# Stability settings:
# A point is considered to have "reached baseline" if it is within TOL
# of the baseline, and the following STABLE_WINDOW points also stay within
# that tolerance. Additionally, at least MIN_TAIL_FRAC of the remaining
# tail must stay within the tolerance.
STABILITY_TOL = 0.015
STABLE_WINDOW = 3
MIN_TAIL_FRAC = 0.80

# Representation order for plotting
PLOT_ITEMS = [
    ("rdkit", "single", "RDKit"),
    ("rdkit_ecfp", "fused", "RDKit + ECFP"),
    ("molformer", "single", "MolFormer"),
    ("molformer_rdkit", "fused", "MolFormer + RDKit"),
    ("chemprop", "single", "Chemprop"),
    ("chemprop_rdkit", "fused", "Chemprop + RDKit"),
]

# Pairing for x-layout: keep model and fused form adjacent
GROUP_KEYS = [
    ["rdkit", "rdkit_ecfp"],
    ["molformer", "molformer_rdkit"],
    ["chemprop", "chemprop_rdkit"],
]

# Fonts
FONT_SUPTITLE = 22
FONT_TITLE = 18
FONT_AXIS = 16
FONT_TICK = 13
FONT_ANNOT = 11
FONT_LEGEND = 13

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
    }
    return mapping.get(acq, acq)


# =========================================================
# Scan experiments
# =========================================================

def scan():
    fused = {}
    single = {}

    fused_pat = re.compile(
        r"^permeability_(\w+)_(\w+)_(EI|greedy|random|entropy|None)_gp(?:_.+)?$"
    )
    single_pat = re.compile(
        r"^permeability_(\w+)_(EI|greedy|random|entropy|None)_gp(?:_.+)?$"
    )

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        fp = d / "results.json"
        if not fp.exists():
            continue

        name = d.name

        m = fused_pat.match(name)
        if m:
            r1, r2, acq = m.group(1).lower(), m.group(2).lower(), m.group(3)
            key = canon_pair(r1, r2)
            fused.setdefault(key, {})[acq] = fp
            continue

        m = single_pat.match(name)
        if m:
            r1, acq = m.group(1).lower(), m.group(2)
            single.setdefault((r1,), {})[acq] = fp

    return single, fused


# =========================================================
# Aggregate mean/std over seeds
# =========================================================

def aggregate(file_path, metric):
    if file_path is None or not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    max_round = max((len(r.get("results", [])) for r in runs if r.get("results")), default=0)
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
    """
    Return earliest point where curve reaches baseline and stays near it.

    Criteria:
    1. y[i] is within tol of baseline
    2. next `stable_window` points are also within tol (or as many as remain)
    3. at least `min_tail_frac` of the remaining tail is within tol

    Fallback:
    choose the point in the final third of the curve that is closest to baseline.
    """
    if baseline is None or len(y) == 0:
        return None

    n = len(y)
    diff = np.abs(y - baseline)

    for i in range(n):
        if diff[i] > tol:
            continue

        j = min(n, i + stable_window)
        local_window_ok = np.all(diff[i:j] <= tol)
        tail_frac = np.mean(diff[i:] <= tol) if i < n else 0.0

        if local_window_ok and tail_frac >= min_tail_frac:
            return {
                "idx": i,
                "n_labeled": float(x[i]),
                "metric_value": float(y[i]),
                "baseline": float(baseline),
                "abs_diff": float(diff[i]),
                "mode": "stable_hit",
            }

    start = max(0, int(np.floor(2 * n / 3)))
    sub_idx = int(np.argmin(diff[start:]))
    i = start + sub_idx

    return {
        "idx": i,
        "n_labeled": float(x[i]),
        "metric_value": float(y[i]),
        "baseline": float(baseline),
        "abs_diff": float(diff[i]),
        "mode": "fallback_closest_in_final_third",
    }


# =========================================================
# Build map from plot keys to experiment maps
# =========================================================

def build_representation_maps():
    single, fused = scan()

    rep_maps = {}

    # singles
    if ("rdkit",) in single:
        rep_maps["rdkit"] = single[("rdkit",)]
    if ("molformer",) in single:
        rep_maps["molformer"] = single[("molformer",)]
    if ("chemprop",) in single:
        rep_maps["chemprop"] = single[("chemprop",)]

    # fused
    rdkit_ecfp_key = canon_pair("rdkit", "ecfp")
    molformer_rdkit_key = canon_pair("molformer", "rdkit")
    chemprop_rdkit_key = canon_pair("chemprop", "rdkit")

    if rdkit_ecfp_key in fused:
        rep_maps["rdkit_ecfp"] = fused[rdkit_ecfp_key]
    if molformer_rdkit_key in fused:
        rep_maps["molformer_rdkit"] = fused[molformer_rdkit_key]
    if chemprop_rdkit_key in fused:
        rep_maps["chemprop_rdkit"] = fused[chemprop_rdkit_key]

    return rep_maps


# =========================================================
# Collect values for all acquisition functions
# =========================================================

def collect_bar_values_for_acq(acq_name):
    rep_maps = build_representation_maps()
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

def plot_one_panel(ax, acq_name, rows, pos_map):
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

        if np.isnan(row["n_labeled_at_stable"]):
            annotate_text.append("missing")
        else:
            annotate_text.append(f"n={int(round(row['n_labeled_at_stable']))}")

    bars = ax.bar(
        xs,
        heights,
        width=BAR_WIDTH,
        color=facecolors,
        edgecolor=EDGECOLOR,
        linewidth=1.5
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
            fontsize=FONT_ANNOT
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=FONT_TICK)
    ax.set_title(pretty_acq_name(acq_name), fontsize=FONT_TITLE, pad=14)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    ax.grid(axis="y", alpha=0.3)

    return np.array([v for v in heights if not np.isnan(v)], dtype=float)


# =========================================================
# Main plot
# =========================================================

def make_all_acq_panels():
    pos_map = compute_positions()
    all_rows = {acq: collect_bar_values_for_acq(acq) for acq in ACQS}

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), sharey=True)
    axes = axes.flatten()

    all_finite = []

    for ax, acq in zip(axes, ACQS):
        finite_vals = plot_one_panel(ax, acq, all_rows[acq], pos_map)
        if finite_vals.size > 0:
            all_finite.extend(finite_vals.tolist())

    if len(all_finite) > 0:
        all_finite = np.array(all_finite, dtype=float)
        ymin = np.nanmin(all_finite)
        ymax = np.nanmax(all_finite)
        pad = 0.12 * (ymax - ymin if ymax > ymin else 1.0)
        for ax in axes:
            ax.set_ylim(ymin - pad, ymax + pad)

    fig.supylabel(r"Test $R^2$ at baseline stabilization", fontsize=FONT_AXIS, x=0.04)

    fig.supxlabel("Molecular Representation", fontsize=FONT_AXIS, y=0.05)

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
        bbox_to_anchor=(0.5, 0.98)
    )

    # fig.suptitle(
    #     "Baseline-stabilization test R2 across acquisition functions",
    #     fontsize=FONT_SUPTITLE,
    #     y=0.995
    # )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.90,
        bottom=0.18,
        wspace=0.18,
        hspace=0.42
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_png = OUT_DIR / f"baseline_stabilization_bar_all_acq_panels_{METRIC}_colored_patterned.png"
    out_pdf = OUT_DIR / f"baseline_stabilization_bar_all_acq_panels_{METRIC}_colored_patterned.pdf"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {out_png}")
    print(f"[SAVED] {out_pdf}")

    if SAVE_TXT_SUMMARY:
        summary_fp = OUT_DIR / f"baseline_stabilization_bar_all_acq_panels_{METRIC}_colored_patterned_summary.txt"
        with open(summary_fp, "w") as f:
            f.write(f"METRIC = {METRIC}\n")
            f.write(f"STABILITY_TOL = {STABILITY_TOL}\n")
            f.write(f"STABLE_WINDOW = {STABLE_WINDOW}\n")
            f.write(f"MIN_TAIL_FRAC = {MIN_TAIL_FRAC}\n\n")

            for acq in ACQS:
                f.write(f"=== {pretty_acq_name(acq)} ===\n")
                for row in all_rows[acq]:
                    f.write(
                        f"{row['label']}: "
                        f"bar_value={row['bar_value']}, "
                        f"n_labeled_at_stable={row['n_labeled_at_stable']}, "
                        f"baseline={row['baseline']}, "
                        f"mode={row['mode']}\n"
                    )
                f.write("\n")

        print(f"[SAVED] {summary_fp}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    make_all_acq_panels()