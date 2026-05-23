import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# CONFIG
# =========================================================
DATASET = "permeability"
METRIC = "retrieval_rate_test"
UQ = "EI"

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/permeability_overlay_styled")

TRANSFORMER_HINTS = {"molformer", "chemberta", "unimol", "chemformer", "smiles", "transformer"}

# =========================================================
# Aggregation
# =========================================================
def aggregate(file_path, metric):
    if file_path is None or not file_path.exists():
        return None

    with open(file_path, "r") as f:
        runs = json.load(f)

    if not runs:
        return None

    xs, ys, ys_std = [], [], []
    max_round = max(len(r.get("results", [])) for r in runs)

    for r in range(max_round):
        n_vals, m_vals = [], []
        for run in runs:
            results = run.get("results", [])
            if len(results) > r:
                rec = results[r]
                if metric in rec and rec[metric] is not None:
                    n_vals.append(rec["n_labeled"])
                    m_vals.append(rec[metric])

        if not m_vals:
            continue

        xs.append(np.mean(n_vals))
        ys.append(np.mean(m_vals))
        ys_std.append(np.std(m_vals))

    if not xs:
        return None

    xs, ys, ys_std = map(np.array, (xs, ys, ys_std))
    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order]

# =========================================================
# Scan results (UQ only)
# =========================================================
def scan_uq():
    single = {}
    fused = {}

    single_pat = re.compile(rf"^{DATASET}_(\w+)_({UQ})_gp$")
    fused_pat  = re.compile(rf"^{DATASET}_(\w+)_(\w+)_({UQ})_gp$")

    for d in RESULTS_DIR.iterdir():
        if not d.is_dir():
            continue

        name = d.name

        m = fused_pat.fullmatch(name)
        if m:
            r1, r2 = m.group(1), m.group(2)
            fused[(r1, r2)] = d / "results.json"
            continue

        m = single_pat.fullmatch(name)
        if m:
            rep = m.group(1)
            single[(rep,)] = d / "results.json"

    return single, fused

# =========================================================
# Styling
# =========================================================
def is_transformer_label(label: str) -> bool:
    lab = label.lower()
    return any(h in lab for h in TRANSFORMER_HINTS)

def build_color_pool():
    pool = []
    for cmap_name in ["tab20", "tab20b", "tab20c"]:
        cmap = plt.get_cmap(cmap_name)
        pool.extend([cmap(i) for i in range(cmap.N)])
    # add explicit neutrals
    pool.extend([
        (0, 0, 0, 1),            # black
        (0.35, 0.35, 0.35, 1),   # dark gray
        (0.6, 0.6, 0.6, 1),      # light gray
    ])
    return pool

def assign_styles(labels):
    """
    Color rule:
      - singles: color keyed by rep
      - fused:   color keyed by full pair "rep1+rep2"  ✅ fixes your issue
    """
    color_pool = build_color_pool()

    # Markers help separate groups when colors eventually repeat
    single_markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    fused_markers  = ["+", "x", "*", "h", "H", "p", "d", "|", "_"]

    # Create a stable list of color keys
    # singles use "rep"; fused use "rep1+rep2"
    color_keys = []
    for lab in labels:
        if "+" in lab:
            key = lab  # fused gets unique key
        else:
            key = lab  # single rep
        if key not in color_keys:
            color_keys.append(key)

    color_map = {k: color_pool[i % len(color_pool)] for i, k in enumerate(color_keys)}

    styles = {}
    for i, lab in enumerate(labels):
        fused = ("+" in lab)
        transformerish = is_transformer_label(lab)

        # Linestyle rules
        if not fused and not transformerish:
            ls = "-"
        elif fused and not transformerish:
            ls = "--"
        elif not fused and transformerish:
            ls = ":"
        else:
            ls = "-."

        key = lab if fused else lab  # singles keyed by rep name; fused keyed by full label
        col = color_map[key]

        if fused:
            mk = fused_markers[i % len(fused_markers)]
        else:
            mk = single_markers[i % len(single_markers)]

        styles[lab] = {
            "color": col,
            "linestyle": ls,
            "linewidth": 2.0 if not fused else 1.6,
            "alpha": 0.95 if not fused else 0.9,
            "marker": mk,
            "markersize": 4 if not fused else 4,
            "markevery": 2,
            "markerfacecolor": "none" if fused else col,
            "markeredgewidth": 0.9,
        }

    return styles

# =========================================================
# Overlay plot
# =========================================================
def plot_overlay(metric):
    single, fused = scan_uq()

    series = {}
    for (rep,), fp in single.items():
        series[rep] = fp
    for (r1, r2), fp in fused.items():
        series[f"{r1}+{r2}"] = fp

    if not series:
        print(f"[SKIP] No results found for {DATASET} with UQ={UQ}")
        return

    labels_sorted = sorted(series.keys(), key=lambda s: s.lower())
    styles = assign_styles(labels_sorted)

    plt.figure(figsize=(13, 7))

    plotted = 0
    for label in labels_sorted:
        agg = aggregate(series[label], metric)
        if agg is None:
            continue

        x, y, ystd = agg
        st = styles[label]

        plt.plot(
            x, y,
            label=label,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            alpha=st["alpha"],
            marker=st["marker"],
            markersize=st["markersize"],
            markevery=st["markevery"],
            markerfacecolor=st["markerfacecolor"],
            markeredgewidth=st["markeredgewidth"],
        )
        plotted += 1

    if plotted == 0:
        plt.close()
        print(f"[SKIP] Found folders but nothing plottable for metric={metric}")
        return

    plt.xlabel("n_labeled")
    plt.ylabel(metric)
    plt.title(f"{DATASET} — {UQ} — overlay (singles solid, fused dashed; fused pairs get unique colors)")
    plt.grid(alpha=0.3)

    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, fontsize=8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / f"overlay_{DATASET}_{UQ}_{metric}_uniqueFusedColors.pdf"
    png_out = OUT_DIR / f"overlay_{DATASET}_{UQ}_{metric}_uniqueFusedColors.png"

    plt.tight_layout()
    plt.savefig(pdf_out)
    plt.savefig(png_out, dpi=300)
    plt.close()

    print(f"[SAVED] {pdf_out}")
    print(f"[SAVED] {png_out}")
    print(f"[INFO] Plotted {plotted} curves.")

if __name__ == "__main__":
    plot_overlay(METRIC)
