import json
from pathlib import Path
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt


def _infer_label_from_path(p: Path) -> str:
    """Prioritize parent directory name; otherwise use file stem."""
    if p.parent.name and p.parent.name != ".":
        return p.parent.name
    return p.stem


def _aggregate_one_file(file_path: Path, metric_key: str):
    """
    Read a single results.json file and aggregate by round:
      - x: data volume (mean of n_labeled for the same round)
      - y: mean of the metric
      - y_std: std of the metric
    """
    with open(file_path, "r") as f:
        all_runs = json.load(f)

    # Find the maximum number of rounds across all runs to support variable-length rounds
    max_round = 0
    for run in all_runs:
        max_round = max(max_round, len(run["results"]))

    xs, ys, ys_std, ns = [], [], [], []

    for r in range(1, max_round + 1):
        n_labeled_vals = []
        metric_vals = []
        for run in all_runs:
            results = run["results"]
            if len(results) >= r:
                h = results[r - 1]  # 0-based index for round r
                key = metric_key
                if key is None:
                    continue
                if "n_labeled" in h and key in h:
                    n_labeled_vals.append(h["n_labeled"])
                    metric_vals.append(h[key])

        if len(metric_vals) == 0:
            continue

        xs.append(float(np.mean(n_labeled_vals)))  # data volume (mean n_labeled)
        ys.append(float(np.mean(metric_vals)))  # mean metric
        ys_std.append(float(np.std(metric_vals)))  # std of metric
        ns.append(len(metric_vals))  # number of repeats for this point

    xs = np.array(xs)
    ys = np.array(ys)
    ys_std = np.array(ys_std)
    ns = np.array(ns, dtype=int)

    order = np.argsort(xs)
    return xs[order], ys[order], ys_std[order], ns[order]


def visualize_al_curves(
    result_files: List[str],
    metric_key: str,
    labels: Optional[List[str]] = None,
    title: Optional[str] = None,
    xlabel: str = "Labeled data volume",
    ylabel: Optional[str] = None,
    save_path: Optional[str] = None,
):
    """
    Read multiple results.json files and plot Active Learning curves (mean±std) on the same figure.

    Returns
    -------
    aggregates : List[dict], each containing aggregated data (x, mean, std, n_repeats_per_point) for that file.
    """
    plt.figure(figsize=(7, 5))
    if ylabel is None:
        ylabel = metric_key

    aggregates = []
    curve_entries = []  # non-baseline AL curves
    baseline_entries = []  # GP-once baselines

    for i, rf in enumerate(result_files):
        p = Path(rf)
        x, y, ystd, npts = _aggregate_one_file(p, metric_key)
        aggregates.append({"file": str(p), "x": x, "mean": y, "std": ystd, "n": npts})

        if labels is not None and i < len(labels):
            name = labels[i]
        else:
            name = _infer_label_from_path(p)

        is_baseline = ("None" in p.parent.name) or ("None" in p.stem)

        if is_baseline:
            if len(y) == 0:
                continue
            # the mean of baseline
            baseline_y = float(np.mean(y))
            baseline_entries.append(
                {"file": str(p), "y": baseline_y, "label": name, "x_ref": float(np.mean(x)) if len(x) > 0 else None}
            )
        else:
            # AL curves: mean±std
            curve_entries.append({"x": x, "y": y, "ystd": ystd, "label": name})
            plt.plot(x, y, label=name)
            plt.fill_between(x, y - ystd, y + ystd, alpha=0.3)

    # baselines: horizontal lines
    if baseline_entries:
        if curve_entries:
            # Get x range from AL curves
            x_min = min(float(c["x"][0]) for c in curve_entries if len(c["x"]) > 0)
            x_max = max(float(c["x"][-1]) for c in curve_entries if len(c["x"]) > 0)
        else:
            xs_ref = [b["x_ref"] for b in baseline_entries if b["x_ref"] is not None]
            if xs_ref:
                x_min = 0.0
                x_max = max(xs_ref)
            else:
                x_min, x_max = 0.0, 1.0  # fallback

        for b in baseline_entries:
            plt.hlines(
                y=b["y"],
                xmin=x_min,
                xmax=x_max,
                colors="black",
                linestyles="dashed",
                label=b["label"],
            )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

    return aggregates


if __name__ == "__main__":
    # result_files = [
    #     "./results/Lipo_molformer_EI_gp/results.json",
    #     # "./results/Lipo_unimol_1.1_EI_gp/results.json",
    #     "./results/Lipo_unimol_164_EI_gp/results.json",
    #     "./results/Lipo_chemberta_EI_gp/results.json",
    # ]
    # # labels = ["MoLFormer-1.1B+EI", "UniMol-1.1B+EI", "UniMol-164M+EI", "ChemBERTa-100M+EI"]
    # labels = ["MoLFormer-1.1B+EI", "UniMol-164M+EI", "ChemBERTa-100M+EI"]

    # result_files = [
    #     "./results/Lipo_Chemprop_EI_gp/results.json",
    #     "./results/Lipo_Chemprop_rdkit_EI_gp/results.json",
    #     "./results/Lipo_Chemprop_None_gp/results.json",
    # ]
    # labels = ["Chemprop+EI", "Chemprop+RDKit+EI", "baseline"]

    result_files = [
        "./results/ESOL_Chemprop_EI_gp/results.json",
        "./results/ESOL_rdkit_EI_gp/results.json",
        # "./results/Lipo_Chemprop_random_gp/results.json",
        # "./results/Lipo_Chemprop_EI_gp_gnn_retrain/results.json",
        # "./results/Lipo_Chemprop_None_gp/results.json",
    ]
    # labels = ["GNN pretrain+EI", "GNN pretrain+random", "GNN retrain+EI", "baseline"]
    labels = ["GNN pretrain+EI", "RDKit+EI"]

    # result_files = [
    #     "./results/permeability_ecfp_EI/results.json",
    #     "./results/permeability_rdkit_EI/results.json",
    #     "./results/permeability_unimol_EI/results.json",
    #     "./results/permeability_unimol_ecfp_EI/results.json",
    # ]
    # labels = ["ECFP+EI", "RDKit+EI", "UniMol+EI", "UniMol+ECFP+EI"]

    # result_files = [
    #     "./results/permeability_unimol_EI/results.json",
    #     "./results/permeability_ecfp_EI/results.json",
    #     "./results/permeability_rdkit_EI/results.json",
    #     "./results/permeability_unimol_ecfp_EI/results.json",
    #     "./results/permeability_Chemprop_EI/results.json",
    #     "./results/permeability_Chemprop_rdkit_EI/results.json",
    # ]
    # labels = ["UniMol+EI", "ECFP+EI", "RDKit+EI", "UniMol+ECFP+EI", "Chemprop+EI", "Chemprop+RDKit+EI"]

    # result_files = [
    #     "./results/Lipo_Chemprop_EI/results.json",
    #     "./results/Lipo_AttentiveFP_EI/results.json",
    #     "./results/Lipo_Chemprop_ecfp_EI/results.json",
    #     "./results/Lipo_AttentiveFP_ecfp_EI/results.json",
    #     "./results/Lipo_Chemprop_rdkit_EI/results.json",
    #     "./results/Lipo_AttentiveFP_rdkit_EI/results.json",
    # ]
    # labels = ["Chemprop+EI", "AttentiveFP+EI", "Chemprop+ECFP+EI", "AttentiveFP+ECFP+EI", "Chemprop+RDKit+EI", "AttentiveFP+RDKit+EI"]

    # visualize_al_curves(
    #     result_files=result_files,
    #     # metric_key="R2_test",  # R2_test, RMSE_test, retrieval_rate_test, top_retrieval, scaffold_retrieval
    #     metric_key="top_retrieval",  # R2_test, RMSE_test, retrieval_rate_test, top_retrieval, scaffold_retrieval
    #     labels=labels,
    #     title="Lipo",
    #     xlabel="Number of Labeled Samples",
    #     ylabel="Top retrieval rate",
    #     save_path="./plots/Lipo_transformer_top.pdf",
    # )

    # visualize_al_curves(
    #     result_files=result_files,
    #     metric_key="R2_test",  # R2_test, RMSE_test, retrieval_rate_test, top_retrieval, scaffold_retrieval
    #     labels=labels,
    #     title="Active Learning Curves on Lipo Dataset",
    #     xlabel="Number of Labeled Samples",
    #     ylabel="Test $R^2$",
    #     save_path="./plots/Lipo_chemprop_ablate_r2.pdf",
    # )
    visualize_al_curves(
        result_files=result_files,
        metric_key="scaffold_retrieval",  # R2_test, RMSE_test, retrieval_rate_test, top_retrieval, scaffold_retrieval
        labels=labels,
        title="Active Learning Curves on ESOL Dataset",
        xlabel="Number of Labeled Samples",
        ylabel="Scaffold retrieval rate",
        save_path="./plots/ESOL_chemprop_ablate_scaffold.pdf",
    )
