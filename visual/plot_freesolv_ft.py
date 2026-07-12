"""
Plot the FreeSolv EI active-learning curves for:
  Chemprop (GNN, per-round retrain),
  ChemBERTa / MoLFormer fine-tuned,
  ChemBERTa / MoLFormer frozen.

Reuses visualize_al_curves from visual/plots.py so the figure style matches the
rest of the project. Run from the repo root:  python -m visual.plot_freesolv_ft
"""
from visual.plots import visualize_al_curves


# Order chosen so the two families (FT vs frozen) read together, GNN last.
RESULT_FILES = [
    "./results/FreeSolv_Chemprop_EI_gp_scaffold_gnn_retrain/results.json",
    "./results/FreeSolv_molformer_ft_EI_gp_scaffold/results.json",
    "./results/FreeSolv_chemberta_ft_EI_gp_scaffold/results.json",
    "./results/FreeSolv_molformer_EI_gp_scaffold/results.json",
    "./results/FreeSolv_chemberta_EI_gp_scaffold/results.json",
]
LABELS = [
    "Chemprop (GNN)",
    "MoLFormer FT",
    "ChemBERTa FT",
    "MoLFormer Frozen",
    "ChemBERTa Frozen",
]

# metric_key -> (nice y-axis label, output filename)
METRICS = {
    "R2_test": ("Test $R^2$", "FreeSolv_ft_R2_test.pdf"),
    "RMSE_test": ("Test RMSE", "FreeSolv_ft_RMSE_test.pdf"),
    "retrieval_rate_test": ("Test Retrieval Rate", "FreeSolv_ft_retrieval_rate.pdf"),
    "scaffold_retrieval": ("Scaffold Retrieval Rate", "FreeSolv_ft_scaffold_retrieval.pdf"),
}


if __name__ == "__main__":
    for metric_key, (ylabel, fname) in METRICS.items():
        visualize_al_curves(
            result_files=RESULT_FILES,
            metric_key=metric_key,
            labels=LABELS,
            title="Active Learning Curves on FreeSolv (EI)",
            xlabel="Number of Labeled Samples",
            ylabel=ylabel,
            save_path=f"./plots/{fname}",
        )
