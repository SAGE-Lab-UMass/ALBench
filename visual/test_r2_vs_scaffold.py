import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


# =========================================================
# CONFIG
# =========================================================

RESULTS_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/results")
OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots")

DATASETS = ["permeability", "esol", "freesolv", "lipo"]

# Pick the same top representation setup across datasets
# Options here are examples:
#   ("single", "rdkit")
#   ("single", "chemprop")
#   ("fused", ("chemprop", "rdkit"))
#REP_KIND = "fused"
#REP_KEY = ("chemprop", "rdkit")

REP_CONFIGS = [
    ("fused", ("chemprop", "rdkit")),
    ("single", "rdkit"),
    ("single", "chemprop"),
]

#REP_KIND = "single"
#REP_KEY = ("chemprop")

# Which acquisition function to analyze
ACQ = "entropy"

R2_KEY = "R2_test"
SCAFFOLD_KEY = "scaffold_retrieval"

# True: gain at round t relative to initial round
# False: gain between consecutive rounds
USE_CUMULATIVE_GAIN = True

# Plot style
POINT_ALPHA = 0.8
POINT_SIZE = 55
LINEWIDTH = 2.5
FONT_TITLE = 18
FONT_PANEL = 15
FONT_AXIS = 14
FONT_TICK = 11
FONT_TEXT = 10


# =========================================================
# HELPERS
# =========================================================

def canon_pair(a: str, b: str):
    return tuple(sorted([a.lower(), b.lower()]))


def pretty_dataset(ds: str) -> str:
    mapping = {
        "permeability": "Permeability",
        "esol": "ESOL",
        "freesolv": "FreeSolv",
        "lipo": "Lipo",
    }
    return mapping.get(ds, ds)


def rep_title(rep_kind, rep_key):
    if rep_kind == "single":
        mapping = {
            "rdkit": "RDKit",
            "chemprop": "Chemprop",
            "molformer": "MolFormer",
            "ecfp": "ECFP",
        }
        return mapping.get(rep_key.lower(), rep_key)
    else:
        a, b = rep_key
        mapping = {
            canon_pair("chemprop", "rdkit"): "Chemprop + RDKit",
            canon_pair("rdkit", "ecfp"): "RDKit + ECFP",
            canon_pair("molformer", "rdkit"): "MolFormer + RDKit",
        }
        return mapping.get(canon_pair(a, b), f"{a} + {b}")


def choose_preferred_path(old_fp, new_fp, rep_parts):
    """
    Preserve prior behavior as much as possible, but for Chemprop and
    Chemprop+RDKit prefer gnn_retrain if duplicates exist.
    """
    if old_fp is None:
        return new_fp

    rep_parts = [r.lower() for r in rep_parts]
    needs_gnn_pref = (
        (len(rep_parts) == 1 and rep_parts[0] == "chemprop")
        or (len(rep_parts) == 2 and canon_pair(rep_parts[0], rep_parts[1]) == canon_pair("chemprop", "rdkit"))
    )

    if not needs_gnn_pref:
        return old_fp

    old_has = "gnn_retrain" in old_fp.parent.name.lower()
    new_has = "gnn_retrain" in new_fp.parent.name.lower()

    if new_has and not old_has:
        return new_fp

    return old_fp


# =========================================================
# SCAN EXPERIMENTS
# =========================================================

def scan():
    fused = {}
    single = {}

    valid_acqs = {"EI", "greedy", "random", "entropy", "None"}
    valid_datasets = {d.lower() for d in DATASETS}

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
            key = (dataset, (rep_parts[0],))
            single.setdefault(key, {})
            old_fp = single[key].get(acq)
            single[key][acq] = choose_preferred_path(old_fp, fp, rep_parts)

        elif len(rep_parts) == 2:
            key = (dataset, canon_pair(rep_parts[0], rep_parts[1]))
            fused.setdefault(key, {})
            old_fp = fused[key].get(acq)
            fused[key][acq] = choose_preferred_path(old_fp, fp, rep_parts)

    return single, fused


def get_results_fp(dataset, rep_kind, rep_key, acq, single, fused):
    if rep_kind == "single":
        key = (dataset, (rep_key.lower(),))
        acq_map = single.get(key)
    else:
        key = (dataset, canon_pair(rep_key[0], rep_key[1]))
        acq_map = fused.get(key)

    if acq_map is None:
        return None
    return acq_map.get(acq)


# =========================================================
# LOAD + ALIGN
# =========================================================

def load_runs(results_fp: Path):
    with open(results_fp, "r") as f:
        return json.load(f)


def get_run_series(run, metric_key):
    vals = []
    n_labeled = []
    for rec in run.get("results", []):
        vals.append(rec.get(metric_key, np.nan))
        n_labeled.append(rec.get("n_labeled", np.nan))
    return np.array(n_labeled, dtype=float), np.array(vals, dtype=float)


def aligned_metric_arrays(run, key1, key2):
    n1, v1 = get_run_series(run, key1)
    n2, v2 = get_run_series(run, key2)

    m = min(len(v1), len(v2))
    n = n1[:m]
    v1 = v1[:m]
    v2 = v2[:m]

    mask = ~np.isnan(v1) & ~np.isnan(v2)
    return n[mask], v1[mask], v2[mask]


def compute_gains(values, cumulative=True):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.array([], dtype=float)

    if cumulative:
        return values[1:] - values[0]
    else:
        return values[1:] - values[:-1]


def collect_gain_pairs(runs, r2_key, scaffold_key, cumulative=True):
    x_scaffold_gain = []
    y_r2_gain = []

    for run in runs:
        n_lab, r2_vals, scaffold_vals = aligned_metric_arrays(run, r2_key, scaffold_key)

        if len(r2_vals) < 2:
            continue

        r2_gain = compute_gains(r2_vals, cumulative=cumulative)
        scaffold_gain = compute_gains(scaffold_vals, cumulative=cumulative)

        m = min(len(r2_gain), len(scaffold_gain))
        if m == 0:
            continue

        x_scaffold_gain.extend(scaffold_gain[:m].tolist())
        y_r2_gain.extend(r2_gain[:m].tolist())

    return np.array(x_scaffold_gain, dtype=float), np.array(y_r2_gain, dtype=float)


def fit_line(x, y):
    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)
    xs = np.linspace(np.min(x), np.max(x), 200)
    ys = model.predict(xs.reshape(-1, 1))
    return xs, ys, model.coef_[0], model.intercept_


# =========================================================
# PLOT
# =========================================================

#def main():
    #single, fused = scan()

    #fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=False, sharey=False)

def make_plot(REP_KIND, REP_KEY, single, fused):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=False, sharey=False)
    axes = axes.flatten()

    all_stats = []

    for ax, dataset in zip(axes, DATASETS):
        results_fp = get_results_fp(dataset, REP_KIND, REP_KEY, ACQ, single, fused)

        if results_fp is None or not results_fp.exists():
            ax.text(0.5, 0.5, "Missing", transform=ax.transAxes,
                    ha="center", va="center", fontsize=FONT_PANEL)
            ax.set_title(pretty_dataset(dataset), fontsize=FONT_PANEL)
            ax.grid(alpha=0.2)
            continue

        runs = load_runs(results_fp)

        x_scaffold_gain, y_r2_gain = collect_gain_pairs(
            runs,
            r2_key=R2_KEY,
            scaffold_key=SCAFFOLD_KEY,
            cumulative=USE_CUMULATIVE_GAIN,
        )

        if len(x_scaffold_gain) < 2:
            ax.text(0.5, 0.5, "Not enough data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=FONT_PANEL)
            ax.set_title(pretty_dataset(dataset), fontsize=FONT_PANEL)
            ax.grid(alpha=0.2)
            continue

        pearson_r, pearson_p = pearsonr(x_scaffold_gain, y_r2_gain)
        spearman_rho, spearman_p = spearmanr(x_scaffold_gain, y_r2_gain)

        xs_line, ys_line, slope, intercept = fit_line(x_scaffold_gain, y_r2_gain)

        # predicted y values at the observed x points
        y_pred = slope * x_scaffold_gain + intercept

        # regression fit metrics
        fit_r2 = r2_score(y_r2_gain, y_pred)
        fit_rmse = np.sqrt(mean_squared_error(y_r2_gain, y_pred))


        ax.scatter(
            x_scaffold_gain,
            y_r2_gain,
            s=POINT_SIZE,
            alpha=POINT_ALPHA,
            color="darkgray"
        )


        ax.plot(xs_line, ys_line, linewidth=LINEWIDTH, color='black')

        ax.set_title(pretty_dataset(dataset), fontsize=FONT_PANEL)
        ax.tick_params(axis="both", labelsize=FONT_TICK)
        ax.grid(alpha=0.3)

        stats_text = (
            #f"Pearson r = {pearson_r:.3f}\n"
            f"Spearman ρ = {spearman_rho:.3f}\n"
            #f"Fit $R^2$ = {fit_r2:.3f}\n"
            f"RMSE = {fit_rmse:.3f}\n"
            f"N = {len(x_scaffold_gain)}"
        )

        ax.text(
            0.03, 0.97,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=FONT_TEXT,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
        )

        all_stats.append({
            "dataset": dataset,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
            "fit_r2": fit_r2,
            "fit_rmse": fit_rmse,
            "slope": slope,
            "intercept": intercept,
            "n_points": len(x_scaffold_gain),
            "results_fp": str(results_fp),
        })


    if USE_CUMULATIVE_GAIN:
        fig.supxlabel("Scaffold retrieval gain", fontsize=FONT_AXIS)
        fig.supylabel(r"Test $R^2$ gain", fontsize=FONT_AXIS)
    else:
        fig.supxlabel("Per-round scaffold retrieval gain", fontsize=FONT_AXIS)
        fig.supylabel(r"Per-round test $R^2$ gain", fontsize=FONT_AXIS)

    rep_name = rep_title(REP_KIND, REP_KEY)
    #fig.suptitle(f"Scaffold gain vs. test $R^2$ gain ({rep_name}, {ACQ})", fontsize=FONT_TITLE)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.10, wspace=0.22, hspace=0.28)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = "cumulative" if USE_CUMULATIVE_GAIN else "per_round"
    rep_slug = rep_name.lower().replace(" + ", "_").replace(" ", "_")
    out_png = OUT_DIR / f"all_datasets_scaffold_gain_vs_r2_gain_{rep_slug}_{ACQ}_{suffix}.png"
    out_pdf = OUT_DIR / f"all_datasets_scaffold_gain_vs_r2_gain_{rep_slug}_{ACQ}_{suffix}.pdf"
    out_txt = OUT_DIR / f"all_datasets_scaffold_gain_vs_r2_gain_{rep_slug}_{ACQ}_{suffix}_stats.txt"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    with open(out_txt, "w") as f:
        f.write(f"Representation kind: {REP_KIND}\n")
        f.write(f"Representation key: {REP_KEY}\n")
        f.write(f"Representation title: {rep_name}\n")
        f.write(f"Acquisition: {ACQ}\n")
        f.write(f"R2 key: {R2_KEY}\n")
        f.write(f"Scaffold key: {SCAFFOLD_KEY}\n")
        f.write(f"Cumulative gain: {USE_CUMULATIVE_GAIN}\n\n")

        for row in all_stats:
            f.write(f"Dataset: {row['dataset']}\n")
            f.write(f"  results_fp: {row['results_fp']}\n")
            f.write(f"  N points: {row['n_points']}\n")
            f.write(f"  Pearson r: {row['pearson_r']}\n")
            f.write(f"  Pearson p: {row['pearson_p']}\n")
            f.write(f"  Spearman rho: {row['spearman_rho']}\n")
            f.write(f"  Spearman p: {row['spearman_p']}\n")
            f.write(f"  Linear slope: {row['slope']}\n")
            f.write(f"  Linear intercept: {row['intercept']}\n\n")

    print(f"[SAVED] {out_png}")
    print(f"[SAVED] {out_pdf}")
    print(f"[SAVED] {out_txt}")


#if __name__ == "__main__":
    #main()

def main():
    single, fused = scan()

    for rep_kind, rep_key in REP_CONFIGS:
        make_plot(rep_kind, rep_key, single, fused)


if __name__ == "__main__":
    main()
