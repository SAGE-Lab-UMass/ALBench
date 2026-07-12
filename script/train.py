import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

 
import argparse
import json
import pickle
import pandas as pd
import numpy as np

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from model.AL_pipeline import run_active_learning, run_GNN_active_learning, run_surrogate_once, run_FM_gp_active_learning
from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
from utils.helpers import set_seed, get_Xy, get_fuse_Xy, summarize_single_history
from utils.GNN_utils import build_pyg_dataset
from model.GNN_pipeline import run_GNN



parser = argparse.ArgumentParser(description="Run repeated active learning experiments.")
parser.add_argument("--dataset", type=str, default="permeability",
                    help="dataset name")
parser.add_argument("--repr_1", type=str, default="ecfp")
parser.add_argument("--repr_2", type=str, default=None)
parser.add_argument("--model_type", type=str, default="gp", choices=["rf", "gp"],
                    help="base regressor type")
parser.add_argument("--uq", type=str, default=None,
                    help="acquisition function, random / greedy / UCB / EI / PI / entropy. None for baseline")
parser.add_argument("--repeats", type=int, default=10,
                    help="independent experiment repeats")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--init_train_size", type=int, default=200,
                    help="initial training set size for active learning")
parser.add_argument("--iteration", type=int, default=15,
                    help="number of active learning iterations")
parser.add_argument("--batch_size", type=int, default=50,
                    help="active learning batch size")
parser.add_argument("--gnn_train_round", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="retrain the GNN from scratch at each AL round "
                         "(default: True; use --no-gnn_train_round to disable)")
parser.add_argument("--weight_novelty", type=float, default=0.5,
                    help="weight for novelty vs uncertainty in combined acquisition function (0 to 1, only used if uq is novelty_uncertainty)")
parser.add_argument("--novelty_top_k", type=int, default=100,
                    help="for novelty_variance_reduction: prefilter to the top-k most novel compounds, then apply variance reduction within that subset")
parser.add_argument("--split_mode", type=str, default="scaffold",
                    choices=["scaffold", "random"],
                    help="how to split data into train/val/test")
parser.add_argument("--test_ratio", type=float, default=0.1,
                    help="fraction of full dataset assigned to test set when using random split")
parser.add_argument("--val_ratio", type=float, default=0.2,
                    help="fraction of trainval assigned to validation set")
args = parser.parse_args()


import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler



# ================= PCA block diagnostic helper =================
def analyze_block_pca_contributions(
    X_fused,
    chemprop_dim,
    rdkit_dim,
    n_components=50,
    standardize=False,
):
    """
    Analyze whether PCA on a fused [Chemprop | RDKit] matrix is dominated
    by the Chemprop block or the RDKit block.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    import numpy as np

    assert X_fused.shape[1] == chemprop_dim + rdkit_dim, (
        f"Expected total dim {chemprop_dim + rdkit_dim}, got {X_fused.shape[1]}"
    )

    X = X_fused.copy()

    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    n_components = min(n_components, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X)

    comps = pca.components_

    chem_slice = slice(0, chemprop_dim)
    rdkit_slice = slice(chemprop_dim, chemprop_dim + rdkit_dim)

    rows = []
    top_features_by_pc = {}

    for pc_idx in range(comps.shape[0]):
        v = comps[pc_idx]
        sq = v ** 2  # squared loading mass so signs don't cancel

        chem_mass = sq[chem_slice].sum()
        rdkit_mass = sq[rdkit_slice].sum()
        total_mass = chem_mass + rdkit_mass

        chem_frac = chem_mass / total_mass if total_mass > 0 else np.nan
        rdkit_frac = rdkit_mass / total_mass if total_mass > 0 else np.nan

        dominant_block = (
            "Chemprop" if chem_frac > rdkit_frac
            else "RDKit" if rdkit_frac > chem_frac
            else "Tie"
        )

        abs_v = np.abs(v)
        top_idx = np.argsort(abs_v)[::-1][:10]
        top_features = [
            {
                "feature_index": int(i),
                "block": "Chemprop" if i < chemprop_dim else "RDKit",
                "loading": float(v[i]),
                "abs_loading": float(abs_v[i]),
            }
            for i in top_idx
        ]
        top_features_by_pc[f"PC{pc_idx+1}"] = top_features

        rows.append({
            "PC": pc_idx + 1,
            "explained_variance_ratio": float(pca.explained_variance_ratio_[pc_idx]),
            "chemprop_loading_mass": float(chem_mass),
            "rdkit_loading_mass": float(rdkit_mass),
            "chemprop_fraction": float(chem_frac),
            "rdkit_fraction": float(rdkit_frac),
            "dominant_block": dominant_block,
        })

    summary_df = pd.DataFrame(rows)
    return pca, summary_df, top_features_by_pc
# ==============================================================



def random_split_list(data, test_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(data))
    rng.shuffle(idx)

    n_test = int(len(data) * test_ratio)
    test_idx = idx[:n_test]
    trainval_idx = idx[n_test:]

    trainval_set = [data[i] for i in trainval_idx]
    test_set = [data[i] for i in test_idx]
    return trainval_set, test_set


def random_split_train_val(data, val_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(data))
    rng.shuffle(idx)

    n_val = int(len(data) * val_ratio)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    train_set = [data[i] for i in train_idx]
    val_set = [data[i] for i in val_idx]
    return train_set, val_set



if args.uq == "novelty_variance_reduction" and args.model_type != "gp":
    raise ValueError("novelty_variance_reduction is only supported for --model_type gp.")

if args.repr_1 and args.repr_2:
    exp_name = f"{args.dataset}_{args.repr_1}_{args.repr_2}_{args.uq}_{args.model_type}"
elif args.repr_1 and not args.repr_2:
    exp_name = f"{args.dataset}_{args.repr_1}_{args.uq}_{args.model_type}"

exp_name += f"_{args.split_mode}"

if args.uq == "novelty_uncertainty_addition":
    weight_tag = str(args.weight_novelty).replace(".", "p")
    exp_name += f"_wn{weight_tag}"

if args.uq in ["novelty_variance_reduction", "variance_reduction_novelty", "novelty_uncertainty_filter"]:
    if args.novelty_top_k is None:
        raise ValueError("novelty_variance_reduction requires --novelty_top_k.")
    exp_name += f"_topk{args.novelty_top_k}"

# Only tag the run with "_gnn_retrain" when it actually uses a GNN backbone.
# gnn_train_round now defaults to True, but it is a no-op for non-GNN reprs
# (rdkit / ecfp / FM / ...), so those runs must not inherit the suffix.
_gnn_reprs = ["Chemprop", "AttentiveFP"]
if args.gnn_train_round and (
    args.repr_1 in _gnn_reprs or args.repr_2 in _gnn_reprs
):
    exp_name += "_gnn_retrain"

save_path = os.path.join("./results", exp_name)
os.makedirs(save_path, exist_ok=True)

print("CWD:", os.getcwd())
print("ABS save_path:", os.path.abspath(save_path))

print("Experiment settings:")
for k, v in vars(args).items():
    print(f"  {k}: {v}")

all_runs = []

non_GNN_list = ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]
GNN_list = ["Chemprop", "AttentiveFP"]

for r in range(args.repeats):
    seed = args.seed + r
    set_seed(seed)
    print(f"\n=== Running repeat {r+1}/{args.repeats} with seed={seed} ===")

    if r == 0:
        # ---------------- build fixed trainval/test split once ----------------
        if args.dataset == "permeability":
            # permeability is special because it comes from custom CSV files
            builder = MoleculeDatasetBuilder(
                repr_1=args.repr_1,
                repr_2=args.repr_2,
                custom_trainval="./data/train_scaffold_split.csv",
                custom_test="./data/test_scaffold_split.csv",
            )

            if args.split_mode == "scaffold":
                trainval_set, test_set = builder.build()

            elif args.split_mode == "random":
                # merge the full dataset, then create a fixed random test split
                train_part, test_part = builder.build()
                full_dataset = list(train_part) + list(test_part)

                trainval_set, test_set = random_split_list(
                    full_dataset,
                    test_ratio=args.test_ratio,
                    seed=42,   # fixed across repeats
                )
            else:
                raise ValueError(f"Unknown split_mode: {args.split_mode}")

        else:
            # all other datasets use MoleculeDatasetBuilder directly
            if args.split_mode == "scaffold":
                builder = MoleculeDatasetBuilder(
                    repr_1=args.repr_1,
                    repr_2=args.repr_2,
                    split="scaffold",
                    val_ratio=args.val_ratio,
                    seed=42,   # fixed test split across repeats
                    molnet_name=args.dataset,
                )
                trainval_set, test_set = builder.build()

            elif args.split_mode == "random":
                builder = MoleculeDatasetBuilder(
                    repr_1=args.repr_1,
                    repr_2=args.repr_2,
                    split="random",
                    val_ratio=args.val_ratio,
                    seed=42,   # fixed test split across repeats
                    molnet_name=args.dataset,
                )
                trainval_set, test_set = builder.build()

            else:
                raise ValueError(f"Unknown split_mode: {args.split_mode}")

        print(f"Full split sizes: trainval={len(trainval_set)}, test={len(test_set)}")

        pickle.dump(trainval_set, open(os.path.join(save_path, "trainval_set.pkl"), "wb"))
        pickle.dump(test_set, open(os.path.join(save_path, "test_set.pkl"), "wb"))
    else:
        trainval_set = pickle.load(open(os.path.join(save_path, "trainval_set.pkl"), "rb"))
        test_set = pickle.load(open(os.path.join(save_path, "test_set.pkl"), "rb"))

    sys.stdout.flush()

    # ----------------- novelty ECFP setup -----------------
    def is_rdkit_bitvect(x):
        # checks for RDKit ExplicitBitVect/SparseBitVect without importing RDKit internals
        return hasattr(x, "GetNumBits") and hasattr(x, "ToBitString")

    X_pool_ecfp = None  # always define; passed into AL even if not novelty

    print("Ensuring ECFP is stored as RDKit BitVects (not numpy)...")

    def ecfp_from_smiles(smi, radius=2, n_bits=2048):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return DataStructs.ExplicitBitVect(n_bits)
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

    # recompute if missing OR wrong type (e.g., numpy array from older cache)
    # Build separate RDKit BitVects for novelty/Tanimoto.
    # Do NOT overwrite s["ecfp"], because that is the numeric vector used for repr_2 fusion.
    need_recompute_bv = (
        "ecfp_bv" not in trainval_set[0]
        or not is_rdkit_bitvect(trainval_set[0]["ecfp_bv"])
    )

    if need_recompute_bv:
        print("Computing ecfp_bv for novelty/Tanimoto...")
        for s in trainval_set:
            s["ecfp_bv"] = ecfp_from_smiles(s["smiles"])
        for s in test_set:
            s["ecfp_bv"] = ecfp_from_smiles(s["smiles"])

        pickle.dump(trainval_set, open(os.path.join(save_path, "trainval_set.pkl"), "wb"))
        pickle.dump(test_set, open(os.path.join(save_path, "test_set.pkl"), "wb"))


    if args.split_mode == "scaffold":
        train_set, val_set = split_train_val(
            trainval_set,
            split="scaffold",
            val_ratio=args.val_ratio,
            seed=seed,
        )
    elif args.split_mode == "random":
        train_set, val_set = random_split_train_val(
            trainval_set,
            val_ratio=args.val_ratio,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown split_mode: {args.split_mode}")

    print(f"Repeat {r+1}: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    # build fingerprints for novelty as a LIST of RDKit BitVects (not numpy!)
    X_pool_ecfp = [s["ecfp_bv"] for s in train_set]
    X_test_ecfp = [s["ecfp_bv"] for s in test_set]

    # use_gnn = False
    gnn_history = None
    FM_history = None

    # Fixed repr only
    if args.repr_1 in non_GNN_list and not args.repr_2:
        X_pool, y_pool, smiles_pool = get_Xy(train_set, args.repr_1, return_smiles=True)
        X_val, y_val = get_Xy(val_set, args.repr_1)
        X_test, y_test = get_Xy(test_set, args.repr_1)
    # GNN repr only
    elif args.repr_1 in GNN_list and not args.repr_2:
        use_gnn = True
        sec_repr = None
        train_list = build_pyg_dataset(train_set)
        val_list = build_pyg_dataset(val_set)
        test_list = build_pyg_dataset(test_set)
        smiles_pool = pd.Series([s["smiles"] for s in train_set])
        sys.stdout.flush()

        if args.uq and args.gnn_train_round:
            gnn_history = run_GNN_active_learning(
                train_list, val_list, test_list,
                smiles_pool=smiles_pool,
                model_type=args.model_type,
                save_dir=save_path,
                GNN=args.repr_1,
                epochs=50, batch_size=50,
                sec_repr=sec_repr,
                seed=seed,
                strategy=args.uq,
                n_initial=args.init_train_size,
                n_iterations=args.iteration,
                n_batch=args.batch_size,
                X_pool_ecfp=X_pool_ecfp,
                X_test_ecfp=X_test_ecfp,
                weight_novelty=args.weight_novelty,
                novelty_top_k=args.novelty_top_k,
            )
        else:  # includes both no UQ and UQ without GNN retraining
            X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
                train_list, val_list, test_list,
                save_dir=save_path,
                GNN=args.repr_1,
                epochs=50,
                batch_size=50,
                seed=seed,
            )
    # Per-round fine-tuned FM (molformer_ft / chemberta_ft), single repr only.
    # This branch runs the entire AL loop internally (fine-tune + re-embed +
    # GP round each iteration) and returns its own history.
    elif args.repr_1 in ["molformer_ft", "chemberta_ft"] and not args.repr_2:
        FM_history = run_FM_gp_active_learning(
            train_set, val_set, test_set,
            save_dir=save_path,
            model_key=args.repr_1.replace("_ft", ""),
            seed=seed,
            strategy=args.uq,
            n_initial=args.init_train_size,
            n_iterations=args.iteration,
            n_batch=args.batch_size,
            fm_epochs=50, fm_lr=2e-5, fm_batch_size=32,
            embed_batch_size=64, max_length=512,
            patience=5,
        )
    # Fuse FM + fixed representations
    elif args.repr_1 in non_GNN_list and args.repr_2 in non_GNN_list:
        X_pool, y_pool, smiles_pool = get_fuse_Xy(train_set, args.repr_1, args.repr_2, return_smiles=True)
        X_val, y_val = get_fuse_Xy(val_set, args.repr_1, args.repr_2)
        X_test, y_test = get_fuse_Xy(test_set, args.repr_1, args.repr_2)
    # Fuse fixed + GNN | FM + GNN
    elif (args.repr_1 in non_GNN_list and args.repr_2 in GNN_list) or \
         (args.repr_2 in non_GNN_list and args.repr_1 in GNN_list):
        use_gnn = True
        gnn_repr = args.repr_1 if args.repr_1 in GNN_list else args.repr_2
        sec_repr = args.repr_2 if gnn_repr == args.repr_1 else args.repr_1

        train_list = build_pyg_dataset(train_set, sec_repr)
        val_list = build_pyg_dataset(val_set, sec_repr)
        test_list = build_pyg_dataset(test_set, sec_repr)
        smiles_pool = pd.Series([s["smiles"] for s in train_set])
        sys.stdout.flush()

        if args.uq and args.gnn_train_round:
            gnn_history = run_GNN_active_learning(
                train_list, val_list, test_list,
                smiles_pool=smiles_pool,
                model_type=args.model_type,
                save_dir=save_path,
                GNN=args.repr_1,
                epochs=50, batch_size=50,
                sec_repr=sec_repr,
                seed=seed,
                strategy=args.uq,
                n_initial=args.init_train_size,
                n_iterations=args.iteration,
                n_batch=args.batch_size,
                X_pool_ecfp=X_pool_ecfp,
                X_test_ecfp=X_test_ecfp,
                weight_novelty=args.weight_novelty,
                novelty_top_k=args.novelty_top_k,
            )
        else: # includes both no UQ and UQ without GNN retraining
            X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
                train_list, val_list, test_list,
                save_dir=save_path,
                GNN=gnn_repr,
                epochs=50,
                batch_size=50,
                seed=seed,
                sec_repr=sec_repr,
            )
            # ================= PCA block contribution diagnostic =================
            # Only run this for the Chemprop + RDKit fused case
            if ((args.repr_1 == "Chemprop" and args.repr_2 == "rdkit") or
                (args.repr_2 == "Chemprop" and args.repr_1 == "rdkit")):

                print("\n=== Running PCA block contribution diagnostic for Chemprop + RDKit ===")

                # Build the individual representations separately on the SAME train_set
                # so we can determine the true dimensions and ordering.
                X_rdkit_only, y_rdkit_only = get_Xy(train_set, "rdkit")
                rdkit_dim = X_rdkit_only.shape[1]
                fused_dim = X_pool.shape[1]
                chemprop_dim = fused_dim - rdkit_dim

                print("RDKit dim:", rdkit_dim)
                print("Chemprop dim (inferred):", chemprop_dim)
                print("Fused dim from run_GNN:", fused_dim)

                assert chemprop_dim > 0, f"Inferred Chemprop dim is invalid: {chemprop_dim}"
                assert fused_dim == rdkit_dim + chemprop_dim, (
                    f"Dimension mismatch: fused={fused_dim}, rdkit+chemprop={rdkit_dim + chemprop_dim}"
                )

                # Detect ordering using the RDKit block only
                if np.allclose(X_pool[:, :rdkit_dim], X_rdkit_only):
                    print("Detected fused ordering: [RDKit | Chemprop]")

                    # reorder to [Chemprop | RDKit] so the diagnostic function matches its assumption
                    X_chemprop_only = X_pool[:, rdkit_dim:]
                    X_for_diag = np.concatenate([X_chemprop_only, X_rdkit_only], axis=1)

                elif np.allclose(X_pool[:, -rdkit_dim:], X_rdkit_only):
                    print("Detected fused ordering: [Chemprop | RDKit]")
                    X_for_diag = X_pool

                else:
                    print("WARNING: Could not match RDKit block exactly inside fused matrix.")
                    print("Proceeding with current fused ordering assumed as [Chemprop | RDKit].")
                    X_for_diag = X_pool

                pca, summary_df, top_features = analyze_block_pca_contributions(
                    X_fused=X_for_diag,
                    chemprop_dim=chemprop_dim,
                    rdkit_dim=rdkit_dim,
                    n_components=50,
                    standardize=False,   # mimic current surrogate pipeline
                )

                print("\nTop 15 PCs:")
                print(summary_df.head(15).to_string(index=False))

                chemprop_var = summary_df.loc[
                    summary_df["dominant_block"] == "Chemprop",
                    "explained_variance_ratio"
                ].sum()

                rdkit_var = summary_df.loc[
                    summary_df["dominant_block"] == "RDKit",
                    "explained_variance_ratio"
                ].sum()

                print("\nTotal explained variance from Chemprop-dominated PCs:", chemprop_var)
                print("Total explained variance from RDKit-dominated PCs:", rdkit_var)

                print("\nTop loadings for PC1:")
                for row in top_features["PC1"]:
                    print(row)

    if args.uq:
        # FM path is checked first: gnn_train_round defaults to True but is
        # irrelevant to fine-tuned FM runs, which produce their own FM_history.
        if args.repr_1 in ["molformer_ft", "chemberta_ft"] and not args.repr_2:
            history = FM_history
        # if use_gnn:
        elif args.gnn_train_round and args.repr_1 in ["Chemprop", "AttentiveFP"]:
            history = gnn_history
        else:
            history = run_active_learning(X_pool, y_pool, X_val, y_val,
                                          X_test, y_test, smiles_pool,
                                          model_type=args.model_type,
                                          seed=seed,
                                          strategy=args.uq,
                                          n_initial=args.init_train_size,
                                          n_iterations=args.iteration,
                                          n_batch=args.batch_size,
                                          X_pool_ecfp=X_pool_ecfp,
                                          X_test_ecfp=X_test_ecfp,
                                          weight_novelty=args.weight_novelty,
                                          novelty_top_k=args.novelty_top_k,)
    else:
        history = run_surrogate_once(X_pool, y_pool, X_val, y_val,
                                     X_test, y_test, model_type=args.model_type,
                                     seed=seed,)
    summarize_single_history(history)  # Print summary

    history_records = [
        {
            "round": h["round"],
            "n_labeled": h["n_labeled"],
            "RMSE_val": h["RMSE_val"],
            "R2_val": h["R2_val"],
            "RMSE_test": h["RMSE_test"],
            "R2_test": h["R2_test"],
            "retrieval_rate_test": h["retrieval_rate_test"] if "retrieval_rate_test" in h else None,
            "top_retrieval": h["top_retrieval"] if "top_retrieval" in h else None,
            "scaffold_retrieval": h["scaffold_retrieval"] if "scaffold_retrieval" in h else None,
            "batch_mean_nn_test_tanimoto_sim": h.get("batch_mean_nn_test_tanimoto_sim"),
            "batch_mean_nn_test_tanimoto_dist": h.get("batch_mean_nn_test_tanimoto_dist"),
            "batch_median_nn_test_tanimoto_dist": h.get("batch_median_nn_test_tanimoto_dist"),
            "batch_min_nn_test_tanimoto_dist": h.get("batch_min_nn_test_tanimoto_dist"),
            "batch_q10_nn_test_tanimoto_dist": h.get("batch_q10_nn_test_tanimoto_dist"),
            "batch_q25_nn_test_tanimoto_dist": h.get("batch_q25_nn_test_tanimoto_dist"),
            "batch_max_nn_test_tanimoto_sim": h.get("batch_max_nn_test_tanimoto_sim"),
            "batch_top5_mean_nn_test_tanimoto_sim": h.get("batch_top5_mean_nn_test_tanimoto_sim"),
            "batch_top10_mean_nn_test_tanimoto_sim": h.get("batch_top10_mean_nn_test_tanimoto_sim"),
            "batch_frac_nn_test_sim_ge_0p4": h.get("batch_frac_nn_test_sim_ge_0p4"),
            "batch_frac_nn_test_sim_ge_0p5": h.get("batch_frac_nn_test_sim_ge_0p5"),
            "batch_frac_nn_test_sim_ge_0p6": h.get("batch_frac_nn_test_sim_ge_0p6"),
        }
        for h in history
    ]

    run_record = {
        "repeat": r,
        "seed": seed,
        "model_type": args.model_type,
        "uq": args.uq,
        "split_mode": args.split_mode,
        "test_ratio": args.test_ratio if args.split_mode == "random" else None,
        "val_ratio": args.val_ratio,
        "results": history_records,
    }

    all_runs.append(run_record)

# Save all runs to a single JSON file
with open(os.path.join(save_path, "results.json"), "w") as f:
    json.dump(all_runs, f, indent=2)
print(f"\nAll experiments completed. Results saved to {save_path}/results.json")

"""
Results JSON structure:
[
    {
    "repeat": 0,
    "seed": 42,
    "model_type": "rf",
    "uq": "pi",
    "results": [
        {"round": 1, "n_labeled": 525, "MAE": ..., "RMSE": ..., "R2": ...},
        {"round": 2, "n_labeled": 550, "MAE": ..., "RMSE": ..., "R2": ...},
        ...
    ]
    },
    {
    "repeat": 1,
    "seed": 43,
    ...
    },
    ...
]
"""


# import os
# import sys

# ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# if ROOT_DIR not in sys.path:
#     sys.path.insert(0, ROOT_DIR)

    
# import argparse
# import json
# import pickle
# import pandas as pd
# import numpy as np

# from rdkit import Chem, DataStructs
# from rdkit.Chem import AllChem
# from model.AL_pipeline import run_active_learning, run_GNN_active_learning, run_surrogate_once
# from data_tools.dataset import MoleculeDatasetBuilder, split_train_val
# from utils.helpers import set_seed, get_Xy, get_fuse_Xy, summarize_single_history
# from utils.GNN_utils import build_pyg_dataset
# from model.GNN_pipeline import run_GNN



# parser = argparse.ArgumentParser(description="Run repeated active learning experiments.")
# parser.add_argument("--dataset", type=str, default="permeability",
#                     help="dataset name")
# parser.add_argument("--repr_1", type=str, default="ecfp")
# parser.add_argument("--repr_2", type=str, default=None)
# parser.add_argument("--model_type", type=str, default="gp", choices=["rf", "gp"],
#                     help="base regressor type")
# parser.add_argument("--uq", type=str, default=None,
#                     help="acquisition function, random / greedy / UCB / EI / PI / entropy. None for baseline")
# parser.add_argument("--repeats", type=int, default=10,
#                     help="independent experiment repeats")
# parser.add_argument("--seed", type=int, default=42)
# parser.add_argument("--init_train_size", type=int, default=200,
#                     help="initial training set size for active learning")
# parser.add_argument("--iteration", type=int, default=15,
#                     help="number of active learning iterations")
# parser.add_argument("--batch_size", type=int, default=50,
#                     help="active learning batch size")
# parser.add_argument("--gnn_train_round", action="store_true", default=False,
#                     help="whether to retrain GNN at each AL round")
# args = parser.parse_args()

# if args.repr_1 and args.repr_2:
#     exp_name = f"{args.dataset}_{args.repr_1}_{args.repr_2}_{args.uq}_{args.model_type}"
# elif args.repr_1 and not args.repr_2:
#     exp_name = f"{args.dataset}_{args.repr_1}_{args.uq}_{args.model_type}"

# if args.gnn_train_round:
#     exp_name += "_gnn_retrain"

# save_path = os.path.join("./results", exp_name)
# os.makedirs(save_path, exist_ok=True)

# print("CWD:", os.getcwd())
# print("ABS save_path:", os.path.abspath(save_path))

# print("Experiment settings:")
# for k, v in vars(args).items():
#     print(f"  {k}: {v}")

# all_runs = []

# non_GNN_list = ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]
# GNN_list = ["Chemprop", "AttentiveFP"]

# for r in range(args.repeats):
#     seed = args.seed + r
#     set_seed(seed)
#     print(f"\n=== Running repeat {r+1}/{args.repeats} with seed={seed} ===")

#     if r == 0:
#         if args.dataset == "permeability":
#             builder = MoleculeDatasetBuilder(
#                 repr_1=args.repr_1,
#                 repr_2=args.repr_2,
#                 custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
#                 custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
#             )
#         else:
#             builder = MoleculeDatasetBuilder(
#                 repr_1=args.repr_1,
#                 repr_2=args.repr_2,
#                 split="scaffold",
#                 val_ratio=0.2,
#                 seed=42,  # Fix the test set split
#                 molnet_name=args.dataset,
#             )
#         trainval_set, test_set = builder.build()

#         pickle.dump(trainval_set, open(os.path.join(save_path, "trainval_set.pkl"), "wb"))
#         pickle.dump(test_set, open(os.path.join(save_path, "test_set.pkl"), "wb"))
#     else:
#         trainval_set = pickle.load(open(os.path.join(save_path, "trainval_set.pkl"), "rb"))
#         test_set = pickle.load(open(os.path.join(save_path, "test_set.pkl"), "rb"))

#     sys.stdout.flush()

#     # ----------------- novelty ECFP setup -----------------
#     def is_rdkit_bitvect(x):
#         # checks for RDKit ExplicitBitVect/SparseBitVect without importing RDKit internals
#         return hasattr(x, "GetNumBits") and hasattr(x, "ToBitString")

#     X_pool_ecfp = None  # always define; passed into AL even if not novelty

#     if args.uq == "tanimoto":
#         print("Ensuring ECFP is stored as RDKit BitVects (not numpy)...")

#         def ecfp_from_smiles(smi, radius=2, n_bits=2048):
#             mol = Chem.MolFromSmiles(smi)
#             if mol is None:
#                 return DataStructs.ExplicitBitVect(n_bits)
#             return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

#         # recompute if missing OR wrong type (e.g., numpy array from older cache)
#         need_recompute = ("ecfp" not in trainval_set[0]) or (not is_rdkit_bitvect(trainval_set[0]["ecfp"]))

#         if need_recompute:
#             print("Recomputing ecfp for trainval/test (overwriting old cached ecfp)...")
#             for s in trainval_set:
#                 s["ecfp"] = ecfp_from_smiles(s["smiles"])
#             for s in test_set:
#                 s["ecfp"] = ecfp_from_smiles(s["smiles"])

#             # overwrite cache so repeats r>0 use correct type
#             pickle.dump(trainval_set, open(os.path.join(save_path, "trainval_set.pkl"), "wb"))
#             pickle.dump(test_set, open(os.path.join(save_path, "test_set.pkl"), "wb"))
#         else:
#             print("ecfp already present as RDKit BitVects.")
#     # ---------------------------------------------------------------


#     train_set, val_set = split_train_val(
#         trainval_set,
#         split="scaffold",
#         val_ratio=0.2,
#         seed=seed,
#     )

#     # build fingerprints for novelty as a LIST of RDKit BitVects (not numpy!)
#     if args.uq == "tanimoto":
#         X_pool_ecfp = [s["ecfp"] for s in train_set]

#     # use_gnn = False
#     gnn_history = None

#     # Fixed repr only
#     if args.repr_1 in non_GNN_list and not args.repr_2:
#         X_pool, y_pool, smiles_pool = get_Xy(train_set, args.repr_1, return_smiles=True)
#         X_val, y_val = get_Xy(val_set, args.repr_1)
#         X_test, y_test = get_Xy(test_set, args.repr_1)
#     # GNN repr only
#     elif args.repr_1 in GNN_list and not args.repr_2:
#         use_gnn = True
#         train_list = build_pyg_dataset(train_set)
#         val_list = build_pyg_dataset(val_set)
#         test_list = build_pyg_dataset(test_set)
#         smiles_pool = pd.Series([s["smiles"] for s in train_set])
#         sys.stdout.flush()

#         if args.uq and args.gnn_train_round:
#             gnn_history = run_GNN_active_learning(
#                 train_list, val_list, test_list,
#                 smiles_pool=smiles_pool,
#                 model_type=args.model_type,
#                 save_dir=save_path,
#                 GNN=args.repr_1,
#                 epochs=50, batch_size=50,
#                 seed=seed,
#                 strategy=args.uq,
#                 n_initial=args.init_train_size,
#                 n_iterations=args.iteration,
#                 n_batch=args.batch_size,
#                 X_pool_ecfp=X_pool_ecfp
#             )
#         else:  # includes both no UQ and UQ without GNN retraining
#             X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
#                 train_list, val_list, test_list,
#                 save_dir=save_path,
#                 GNN=args.repr_1,
#                 epochs=50,
#                 batch_size=50,
#                 seed=seed,
#             )
#     # Fuse FM + fixed representations
#     elif args.repr_1 in non_GNN_list and args.repr_2 in non_GNN_list:
#         X_pool, y_pool, smiles_pool = get_fuse_Xy(train_set, args.repr_1, args.repr_2, return_smiles=True)
#         X_val, y_val = get_fuse_Xy(val_set, args.repr_1, args.repr_2)
#         X_test, y_test = get_fuse_Xy(test_set, args.repr_1, args.repr_2)
#     # Fuse fixed + GNN | FM + GNN
#     elif (args.repr_1 in non_GNN_list and args.repr_2 in GNN_list) or \
#          (args.repr_2 in non_GNN_list and args.repr_1 in GNN_list):
#         use_gnn = True
#         gnn_repr = args.repr_1 if args.repr_1 in GNN_list else args.repr_2
#         sec_repr = args.repr_2 if gnn_repr == args.repr_1 else args.repr_1

#         train_list = build_pyg_dataset(train_set, sec_repr)
#         val_list = build_pyg_dataset(val_set, sec_repr)
#         test_list = build_pyg_dataset(test_set, sec_repr)
#         smiles_pool = pd.Series([s["smiles"] for s in train_set])
#         sys.stdout.flush()

#         if args.uq and args.gnn_train_round:
#             gnn_history = run_GNN_active_learning(
#                 train_list, val_list, test_list,
#                 smiles_pool=smiles_pool,
#                 model_type=args.model_type,
#                 save_dir=save_path,
#                 GNN=args.repr_1,
#                 epochs=50, batch_size=50,
#                 sec_repr=sec_repr,
#                 seed=seed,
#                 strategy=args.uq,
#                 n_initial=args.init_train_size,
#                 n_iterations=args.iteration,
#                 n_batch=args.batch_size,
#                 X_pool_ecfp=X_pool_ecfp,
#             )
#         else: # includes both no UQ and UQ without GNN retraining
#             X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN(
#                 train_list, val_list, test_list,
#                 save_dir=save_path,
#                 GNN=gnn_repr,
#                 epochs=50,
#                 batch_size=50,
#                 seed=seed,
#                 sec_repr=sec_repr,
#             )

#     if args.uq:
#         # if use_gnn:
#         if args.gnn_train_round:
#             history = gnn_history
#         else:
#             history = run_active_learning(X_pool, y_pool, X_val, y_val,
#                                           X_test, y_test, smiles_pool,
#                                           model_type=args.model_type,
#                                           seed=seed,
#                                           strategy=args.uq,
#                                           n_initial=args.init_train_size,
#                                           n_iterations=args.iteration,
#                                           n_batch=args.batch_size,
#                                           X_pool_ecfp=X_pool_ecfp,)
#     else:
#         history = run_surrogate_once(X_pool, y_pool, X_val, y_val,
#                                      X_test, y_test, model_type=args.model_type,
#                                      seed=seed,)
#     summarize_single_history(history)  # Print summary

#     history_records = [
#         {
#             "round": h["round"],
#             "n_labeled": h["n_labeled"],
#             "RMSE_val": h["RMSE_val"],
#             "R2_val": h["R2_val"],
#             "RMSE_test": h["RMSE_test"],
#             "R2_test": h["R2_test"],
#             "retrieval_rate_test": h["retrieval_rate_test"] if "retrieval_rate_test" in h else None,
#             "top_retrieval": h["top_retrieval"] if "top_retrieval" in h else None,
#             "scaffold_retrieval": h["scaffold_retrieval"] if "scaffold_retrieval" in h else None,
#         }
#         for h in history
#     ]

#     run_record = {
#         "repeat": r,
#         "seed": seed,
#         "model_type": args.model_type,
#         "uq": args.uq,
#         "results": history_records,  # list[dict]
#     }

#     all_runs.append(run_record)

# # Save all runs to a single JSON file
# with open(os.path.join(save_path, "results.json"), "w") as f:
#     json.dump(all_runs, f, indent=2)
# print(f"\nAll experiments completed. Results saved to {save_path}/results.json")

# """
# Results JSON structure:
# [
#     {
#     "repeat": 0,
#     "seed": 42,
#     "model_type": "rf",
#     "uq": "pi",
#     "results": [
#         {"round": 1, "n_labeled": 525, "MAE": ..., "RMSE": ..., "R2": ...},
#         {"round": 2, "n_labeled": 550, "MAE": ..., "RMSE": ..., "R2": ...},
#         ...
#     ]
#     },
#     {
#     "repeat": 1,
#     "seed": 43,
#     ...
#     },
#     ...
# ]
# """
