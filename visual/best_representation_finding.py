import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

DATASET = "permeability"
METRIC = "retrieval_rate_test" #"scaffold_retrieval"          # change if you want another metric
UQ = "EI"                   # EI, Greedy, Random

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/permeability_EI_all")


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
# Scan results (EI only)
# =========================================================

def scan_ei():
    single = {}
    fused = {}

    # Matches any single repr name and EI
    single_pat = re.compile(rf"{DATASET}_(\w+)_({UQ})_gp")
    # Matches any fusion repr1 repr2 and EI
    fused_pat = re.compile(rf"{DATASET}_(\w+)_(\w+)_({UQ})_gp")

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
# Plot helpers
# =========================================================

def nice_label(rep):
    # keep your original capitalization conventions if desired
    return rep

def plot_one(ax, label, fp, metric):
    agg = aggregate(fp, metric)
    if agg is None:
        ax.axis("off")
        return False

    x, y, ystd = agg
    ax.plot(x, y)
    ax.fill_between(x, y - ystd, y + ystd, alpha=0.3)
    ax.set_title(label, fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlabel("n_labeled")
    return True


# =========================================================
# Main combined plot (ALL EI curves)
# =========================================================

def make_all_ei(metric):
    single, fused = scan_ei()

    # sort panels for readability
    singles = sorted([(k[0], v) for k, v in single.items()], key=lambda t: t[0].lower())
    fusions = sorted([(f"{k[0]}+{k[1]}", v) for k, v in fused.items()],
                     key=lambda t: t[0].lower())

    panels = singles + fusions

    if not panels:
        print(f"[SKIP] No EI results found for {DATASET}")
        return

    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    drawn = 0
    for ax, (label, fp) in zip(axes, panels):
        if plot_one(ax, nice_label(label), fp, metric):
            drawn += 1

    for ax in axes[len(panels):]:
        ax.axis("off")

    if drawn == 0:
        plt.close(fig)
        print(f"[SKIP] Found folders but nothing plottable for metric={metric}")
        return

    axes[0].set_ylabel(metric)
    fig.suptitle(f"{DATASET} — EI only — singles + fused", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / f"all_EI_{DATASET}_{metric}.pdf"
    png_out = OUT_DIR / f"all_EI_{DATASET}_{metric}.png"
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)

    print(f"[SAVED] {pdf_out}")
    print(f"[SAVED] {png_out}")


if __name__ == "__main__":
    make_all_ei(METRIC)



# import json
# import re
# from pathlib import Path
# import numpy as np
# import matplotlib.pyplot as plt

# # =========================================================
# # CONFIG
# # =========================================================
# DATASET = "permeability"
# UQ = "EI"                   # overlay EI only
# METRIC = "scaffold_retrieval"          # change if needed

# RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
# OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/permeability_EI_overlay")

# # =========================================================
# # Helpers
# # =========================================================
# def aggregate(file_path: Path, metric: str):
#     if file_path is None or not file_path.exists():
#         return None

#     with open(file_path, "r") as f:
#         runs = json.load(f)

#     if not runs:
#         return None

#     xs, ys, ys_std = [], [], []
#     max_round = max(len(r.get("results", [])) for r in runs)

#     for r in range(max_round):
#         n_vals, m_vals = [], []
#         for run in runs:
#             results = run.get("results", [])
#             if len(results) > r:
#                 rec = results[r]
#                 if metric in rec and rec[metric] is not None:
#                     n_vals.append(rec["n_labeled"])
#                     m_vals.append(rec[metric])

#         if not m_vals:
#             continue

#         xs.append(np.mean(n_vals))
#         ys.append(np.mean(m_vals))
#         ys_std.append(np.std(m_vals))

#     if not xs:
#         return None

#     xs, ys, ys_std = map(np.array, (xs, ys, ys_std))
#     order = np.argsort(xs)
#     return xs[order], ys[order], ys_std[order]


# def scan_ei_results():
#     """
#     Finds ALL permeability EI experiments in RESULTS_DIR, both single and fused.
#     Expected folder names:
#       - permeability_<repr>_EI_gp
#       - permeability_<repr1>_<repr2>_EI_gp
#     """
#     single_pat = re.compile(rf"^{DATASET}_(\w+)_({UQ})_gp$")
#     fused_pat  = re.compile(rf"^{DATASET}_(\w+)_(\w+)_({UQ})_gp$")

#     curves = []  # list of (label, results_json_path)

#     for d in RESULTS_DIR.iterdir():
#         if not d.is_dir():
#             continue

#         name = d.name

#         m = fused_pat.fullmatch(name)
#         if m:
#             r1, r2 = m.group(1), m.group(2)
#             fp = d / "results.json"
#             curves.append((f"{r1}+{r2}", fp))
#             continue

#         m = single_pat.fullmatch(name)
#         if m:
#             rep = m.group(1)
#             fp = d / "results.json"
#             curves.append((rep, fp))
#             continue

#     # stable order for readability
#     curves.sort(key=lambda t: t[0].lower())
#     return curves


# # =========================================================
# # Main: one overlay plot
# # =========================================================
# def plot_all_ei_overlay(metric: str):
#     curves = scan_ei_results()
#     if not curves:
#         print(f"[SKIP] No {DATASET} EI folders found in {RESULTS_DIR}")
#         return

#     plt.figure(figsize=(10, 6))
#     plotted = 0

#     for label, fp in curves:
#         agg = aggregate(fp, metric)
#         if agg is None:
#             continue

#         x, y, ystd = agg
#         plt.plot(x, y, label=label)
#         # optional uncertainty shading (can get messy with many curves)
#         # plt.fill_between(x, y - ystd, y + ystd, alpha=0.10)

#         plotted += 1

#     if plotted == 0:
#         plt.close()
#         print(f"[SKIP] Found EI folders but nothing plottable for metric={metric}")
#         return

#     plt.xlabel("n_labeled")
#     plt.ylabel(metric)
#     plt.title(f"{DATASET} — {UQ} only — all representations (single + fused)")
#     plt.grid(alpha=0.3)

#     # Put legend outside so it doesn't cover curves
#     plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, fontsize=8)

#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     pdf_out = OUT_DIR / f"overlay_{DATASET}_{UQ}_{metric}.pdf"
#     png_out = OUT_DIR / f"overlay_{DATASET}_{UQ}_{metric}.png"

#     plt.tight_layout()
#     plt.savefig(pdf_out)
#     plt.savefig(png_out, dpi=300)
#     plt.close()

#     print(f"[SAVED] {pdf_out}")
#     print(f"[SAVED] {png_out}")
#     print(f"[INFO] Plotted {plotted} curves.")


# if __name__ == "__main__":
#     plot_all_ei_overlay(METRIC)
