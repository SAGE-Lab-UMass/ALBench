"""
postAL_entropy_selection_1600.py

Robust post-AL entropy ranking script.

Important fixes:
- Fails loudly if --gnn_train_round is passed but repr_1/repr_2 do not include a GNN.
- Prints configuration diagnostics so you can verify the intended branch is running.
- Prints entropy/std diagnostics before ranking.
- Raises an error if all entropy values are identical, because sorting would preserve file order.
"""

import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.ensemble import RandomForestRegressor

import torch

from data_tools.dataset import (
    split_train_val,
    compute_ecfp,
    compute_rdkit_descriptors,
    get_pretrained_transformer,
    mean_pool_last_hidden,
)
from utils.helpers import get_Xy, get_fuse_Xy
from utils.GNN_utils import build_pyg_dataset
from acquisition.acq_func import (
    acquisition_random,
    acquisition_greedy,
    acquisition_ucb,
    acquisition_ei,
    acquisition_entropy,
)
from model.AL_pipeline import rf_predict_mean_std
from model.GNN_pipeline import run_GNN, run_GNN_on_round


NON_GNN = ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]
GNN = ["Chemprop", "AttentiveFP"]


# ---------------------------------------------------------
# IO helpers
# ---------------------------------------------------------
def load_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()

    if suf in [".xlsx", ".xls"]:
        try:
            return pd.read_excel(path)
        except ImportError as e:
            raise ImportError(
                "Reading .xlsx requires openpyxl in this environment.\n"
                "Options:\n"
                "  (A) Convert the Excel file to CSV once and pass --candidates_xlsx your.csv\n"
                "  (B) Install openpyxl: conda install -n GNN openpyxl  or pip install openpyxl\n"
                f"Original error: {e}"
            )

    if suf in [".csv", ".tsv"]:
        return pd.read_csv(path, sep="\t" if suf == ".tsv" else ",")

    raise ValueError(f"Unsupported file type: {path}")


def find_smiles_col(df: pd.DataFrame, preferred: str) -> str:
    if preferred and preferred in df.columns:
        return preferred

    for c in ["SMILES", "Smiles", "smiles", "SMILE", "canonical_smiles", "Canonical_SMILES"]:
        if c in df.columns:
            return c

    raise ValueError(f"Could not find a SMILES column. Columns: {list(df.columns)}")


def clean_smiles_series(s: pd.Series) -> pd.Series:
    s = s.dropna().astype(str).str.strip()
    s = s[s != ""]
    return s


def normalize_strategy(s: str) -> str:
    if s is None:
        return "entropy"

    s = str(s).strip()

    mapping = {
        "EI": "EI",
        "ei": "EI",
        "UCB": "UCB",
        "ucb": "UCB",
        "greedy": "greedy",
        "random": "random",
        "entropy": "entropy",
        "Entropy": "entropy",
    }

    if s in mapping:
        return mapping[s]

    key = s.lower()
    if key in mapping:
        return mapping[key]

    raise ValueError(f"Unknown strategy: {s}. Use: entropy/EI/UCB/greedy/random")


# ---------------------------------------------------------
# Surrogate training
# ---------------------------------------------------------
def train_surrogate_model(
    X_train,
    X_val,
    y_train,
    y_val,
    model_type,
    n_components=50,
    subset_size=None,
    random_state=42,
):
    subset_size = len(X_train) if subset_size is None else subset_size

    if len(X_train) > subset_size:
        idx = np.random.choice(len(X_train), subset_size, replace=False)
        X_train_sub = X_train[idx]
        y_train_sub = y_train[idx]
    else:
        X_train_sub = X_train
        y_train_sub = y_train

    pca = PCA(
        n_components=min(n_components, X_train_sub.shape[1], X_train_sub.shape[0]),
        random_state=random_state,
    )

    X_train_pca = pca.fit_transform(X_train_sub)
    X_val_pca = pca.transform(X_val)

    if model_type == "gp":
        kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(
            noise_level=1.0
        )
        sg_model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=3,
            random_state=random_state,
            alpha=1e-3,
        )

    elif model_type == "rf":
        sg_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    sg_model.fit(X_train_pca, y_train_sub)
    y_val_pred = sg_model.predict(X_val_pca)

    return sg_model, pca, y_val_pred


def predict_mean_std(model_type, sg_model, X_pca):
    if model_type == "gp":
        mean, std = sg_model.predict(X_pca, return_std=True)
        return np.asarray(mean).ravel(), np.asarray(std).ravel()

    if model_type == "rf":
        mean, std = rf_predict_mean_std(sg_model, X_pca)
        return np.asarray(mean).ravel(), np.asarray(std).ravel()

    raise ValueError(f"Unknown model_type: {model_type}")


# ---------------------------------------------------------
# Fixed feature computation
# ---------------------------------------------------------
def fit_rdkit_scaler_from_trainval(trainval_set):
    smiles = [s["smiles"] for s in trainval_set]
    _, scaler = compute_rdkit_descriptors(smiles, scaler=None)
    return scaler


def fixed_features_from_smiles(
    smiles_list,
    representation,
    rdkit_scaler=None,
    _transformer_cache=None,
):
    if representation == "ecfp":
        feats = []

        for smi in smiles_list:
            fp = compute_ecfp(smi)

            if fp is None:
                raise ValueError(f"Invalid SMILES for ECFP: {smi}")

            feats.append(fp.astype(np.float32))

        return np.stack(feats, axis=0)

    if representation == "rdkit":
        if rdkit_scaler is None:
            raise ValueError("rdkit_scaler required for rdkit descriptors.")

        mat = compute_rdkit_descriptors(smiles_list, scaler=rdkit_scaler)
        return np.asarray(mat, dtype=np.float32)

    if representation in ["chemberta", "molformer"]:
        if _transformer_cache is None:
            _transformer_cache = {}

        if representation not in _transformer_cache:
            tokenizer, model = get_pretrained_transformer(model=representation)
            model.eval()
            _transformer_cache[representation] = (tokenizer, model)

        tokenizer, model = _transformer_cache[representation]

        with torch.no_grad():
            enc = tokenizer(smiles_list, padding=True, return_tensors="pt")
            out = model(**enc)
            reps = mean_pool_last_hidden(out.last_hidden_state, enc["attention_mask"])

        return np.asarray(reps, dtype=np.float32)

    if representation == "unimol":
        from unimol_tools import UniMolRepr

        clf = UniMolRepr(
            data_type="molecule",
            remove_hs=False,
            model_name="unimolv2",
            model_size="164m",
        )

        unimol_repr = clf.get_repr(smiles_list, return_atomic_reprs=True)
        atoms_repr = unimol_repr["atomic_reprs"]
        pooled = [np.mean(arr, axis=0) for arr in atoms_repr]

        return np.asarray(pooled, dtype=np.float32)

    raise ValueError(f"Unknown fixed representation: {representation}")


def fuse_features(X_gnn, smiles_list, sec_repr, rdkit_scaler=None, transformer_cache=None):
    X_sec = fixed_features_from_smiles(
        smiles_list,
        sec_repr,
        rdkit_scaler=rdkit_scaler,
        _transformer_cache=transformer_cache,
    )

    if X_gnn.shape[0] != X_sec.shape[0]:
        raise RuntimeError(f"Fusion shape mismatch: X_gnn {X_gnn.shape} vs X_sec {X_sec.shape}")

    return np.concatenate([X_gnn, X_sec], axis=1)


# ---------------------------------------------------------
# Reconstruct final surrogate: non-GNN
# ---------------------------------------------------------
def reconstruct_final_surrogate_non_gnn(
    trainval_set,
    test_set,
    seed,
    repr_1,
    repr_2,
    model_type,
    strategy,
    n_initial,
    n_iterations,
    n_batch,
):
    train_set, val_set = split_train_val(
        trainval_set,
        split="scaffold",
        val_ratio=0.2,
        seed=seed,
    )

    if repr_1 in NON_GNN and repr_2 is None:
        X_pool, y_pool, _ = get_Xy(train_set, repr_1, return_smiles=True)
        X_val, y_val = get_Xy(val_set, repr_1)

    elif repr_1 in NON_GNN and repr_2 in NON_GNN:
        X_pool, y_pool, _ = get_fuse_Xy(train_set, repr_1, repr_2, return_smiles=True)
        X_val, y_val = get_fuse_Xy(val_set, repr_1, repr_2)

    else:
        raise ValueError("Non-GNN reconstruction called with invalid reprs.")

    np.random.seed(seed)

    init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    last_sg = None
    last_pca = None

    for it in range(n_iterations):
        print(f"[non-GNN AL] iteration {it + 1}/{n_iterations}, labeled={len(labeled_idx)}")

        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        sg_model, pca_model, _ = train_surrogate_model(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            model_type=model_type,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
        )

        last_sg = sg_model
        last_pca = pca_model

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

        y_best = np.min(y_train_al) if strategy == "EI" else None

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "entropy":
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    if last_sg is None or last_pca is None:
        raise RuntimeError("Failed to reconstruct final surrogate.")

    return last_sg, last_pca


# ---------------------------------------------------------
# Reconstruct final surrogate: GNN/fusion
# ---------------------------------------------------------
def reconstruct_final_surrogate_gnn(
    trainval_set,
    test_set,
    seed,
    repr_1,
    repr_2,
    model_type,
    strategy,
    n_initial,
    n_iterations,
    n_batch,
    gnn_train_round,
    gnn_epochs,
    gnn_batch_size,
    save_dir,
):
    train_set, val_set = split_train_val(
        trainval_set,
        split="scaffold",
        val_ratio=0.2,
        seed=seed,
    )

    if repr_1 in GNN and repr_2 is None:
        gnn_repr = repr_1
        sec_repr = None

    elif (repr_1 in GNN and repr_2 in NON_GNN) or (repr_2 in GNN and repr_1 in NON_GNN):
        gnn_repr = repr_1 if repr_1 in GNN else repr_2
        sec_repr = repr_2 if gnn_repr == repr_1 else repr_1

    else:
        raise ValueError(f"Invalid GNN repr combo: repr_1={repr_1}, repr_2={repr_2}")

    do_manual_fusion = sec_repr is not None

    rdkit_scaler = None
    if do_manual_fusion and sec_repr == "rdkit":
        rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set)

    transformer_cache = {}

    train_list = build_pyg_dataset(train_set)
    val_list = build_pyg_dataset(val_set)
    test_list = build_pyg_dataset(test_set)

    train_smiles = [s["smiles"] for s in train_set]
    val_smiles = [s["smiles"] for s in val_set]

    print("=" * 80)
    print("GNN RECONSTRUCTION MODE")
    print(f"gnn_repr        : {gnn_repr}")
    print(f"sec_repr        : {sec_repr}")
    print(f"manual_fusion   : {do_manual_fusion}")
    print(f"gnn_train_round : {gnn_train_round}")
    print("=" * 80)

    # -----------------------------------------------------
    # Mode 1: train GNN once
    # -----------------------------------------------------
    if not gnn_train_round:
        X_pool_gnn, y_pool, X_val_gnn, y_val, X_test_gnn, y_test = run_GNN(
            train_list,
            val_list,
            test_list,
            save_dir=str(save_dir),
            GNN=gnn_repr,
            epochs=gnn_epochs,
            batch_size=gnn_batch_size,
            seed=seed,
            sec_repr=None,
        )

        if do_manual_fusion:
            X_pool = fuse_features(
                X_pool_gnn,
                train_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
            X_val = fuse_features(
                X_val_gnn,
                val_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
        else:
            X_pool = X_pool_gnn
            X_val = X_val_gnn

        np.random.seed(seed)

        init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
        labeled_idx = list(init_idx)
        unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

        last_sg = None
        last_pca = None

        for it in range(n_iterations):
            print(f"[GNN-once AL] iteration {it + 1}/{n_iterations}, labeled={len(labeled_idx)}")

            X_train_al = X_pool[labeled_idx]
            y_train_al = y_pool[labeled_idx]

            sg_model, pca_model, _ = train_surrogate_model(
                X_train=X_train_al,
                X_val=X_val,
                y_train=y_train_al,
                y_val=y_val,
                model_type=model_type,
                n_components=min(50, X_train_al.shape[1]),
                random_state=seed + it,
            )

            last_sg = sg_model
            last_pca = pca_model

            if len(unlabeled_idx) == 0:
                break

            X_unl = X_pool[unlabeled_idx]
            X_unl_pca = pca_model.transform(X_unl)
            mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

            y_best = np.min(y_train_al) if strategy == "EI" else None

            if strategy == "random":
                new_idx = acquisition_random(unlabeled_idx, n_batch)
            elif strategy == "greedy":
                new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
            elif strategy == "UCB":
                new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
            elif strategy == "EI":
                new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
            elif strategy == "entropy":
                new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            labeled_idx.extend(new_idx)
            unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

        if last_sg is None or last_pca is None:
            raise RuntimeError("Failed to reconstruct final surrogate with GNN-once mode.")

        return last_sg, last_pca, {
            "mode": "gnn_once",
            "gnn_repr": gnn_repr,
            "sec_repr": sec_repr,
            "manual_fusion": bool(do_manual_fusion),
            "rdkit_needed": bool(sec_repr == "rdkit") if sec_repr else False,
            "epochs": gnn_epochs,
            "batch_size": gnn_batch_size,
        }

    # -----------------------------------------------------
    # Mode 2: retrain GNN each AL round
    # -----------------------------------------------------
    np.random.seed(seed)

    init_idx = np.random.choice(len(train_list), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

    last_sg = None
    last_pca = None

    for it in range(n_iterations):
        print(f"[GNN-retrain AL] iteration {it + 1}/{n_iterations}, labeled={len(labeled_idx)}")

        X_pool_gnn, y_pool, X_val_gnn, y_val, X_test_gnn, y_test = run_GNN_on_round(
            train_list_org=train_list,
            val_list_org=val_list,
            test_list_org=test_list,
            labeled_idx=labeled_idx,
            save_dir=str(save_dir),
            GNN=gnn_repr,
            epochs=gnn_epochs,
            batch_size=gnn_batch_size,
            seed=seed,
            sec_repr=None,
        )

        if do_manual_fusion:
            X_pool = fuse_features(
                X_pool_gnn,
                train_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
            X_val = fuse_features(
                X_val_gnn,
                val_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
        else:
            X_pool = X_pool_gnn
            X_val = X_val_gnn

        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        sg_model, pca_model, _ = train_surrogate_model(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            model_type=model_type,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
        )

        last_sg = sg_model
        last_pca = pca_model

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

        y_best = np.min(y_train_al) if strategy == "EI" else None

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "entropy":
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    if last_sg is None or last_pca is None:
        raise RuntimeError("Failed to reconstruct final surrogate with GNN-retrain mode.")

    return last_sg, last_pca, {
        "mode": "gnn_retrain",
        "gnn_repr": gnn_repr,
        "sec_repr": sec_repr,
        "manual_fusion": bool(do_manual_fusion),
        "rdkit_needed": bool(sec_repr == "rdkit") if sec_repr else False,
        "epochs": gnn_epochs,
        "batch_size": gnn_batch_size,
        "final_labeled_idx": np.array(labeled_idx, dtype=int),
    }


# ---------------------------------------------------------
# Candidate embeddings for GNN
# ---------------------------------------------------------
def candidates_gnn_embeddings(
    candidate_samples,
    gnn_meta,
    train_set,
    val_set,
    test_set,
    save_dir,
    seed,
    trainval_set_for_scaler,
):
    gnn_repr = gnn_meta["gnn_repr"]
    sec_repr = gnn_meta.get("sec_repr", None)
    manual_fusion = bool(gnn_meta.get("manual_fusion", False))
    epochs = int(gnn_meta["epochs"])
    batch_size = int(gnn_meta["batch_size"])

    train_list = build_pyg_dataset(train_set)
    val_list = build_pyg_dataset(val_set)
    cand_list = build_pyg_dataset(candidate_samples)

    cand_smiles = [s["smiles"] for s in candidate_samples]

    rdkit_scaler = None
    if manual_fusion and sec_repr == "rdkit":
        rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set_for_scaler)

    transformer_cache = {}

    if gnn_meta["mode"] == "gnn_once":
        X_pool_gnn, y_pool, X_val_gnn, y_val, X_cand_gnn, y_cand = run_GNN(
            train_list,
            val_list,
            cand_list,
            save_dir=str(save_dir),
            GNN=gnn_repr,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            sec_repr=None,
        )

        if manual_fusion and sec_repr is not None:
            X_cand = fuse_features(
                X_cand_gnn,
                cand_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
        else:
            X_cand = X_cand_gnn

        return X_cand

    if gnn_meta["mode"] == "gnn_retrain":
        labeled_idx = gnn_meta["final_labeled_idx"]

        X_pool_gnn, y_pool, X_val_gnn, y_val, X_cand_gnn, y_cand = run_GNN_on_round(
            train_list_org=train_list,
            val_list_org=val_list,
            test_list_org=cand_list,
            labeled_idx=list(labeled_idx),
            save_dir=str(save_dir),
            GNN=gnn_repr,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            sec_repr=None,
        )

        if manual_fusion and sec_repr is not None:
            X_cand = fuse_features(
                X_cand_gnn,
                cand_smiles,
                sec_repr,
                rdkit_scaler,
                transformer_cache,
            )
        else:
            X_cand = X_cand_gnn

        return X_cand

    raise ValueError(f"Unknown gnn mode: {gnn_meta['mode']}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--exp_dir",
        type=str,
        required=True,
        help="Experiment folder containing trainval_set.pkl and test_set.pkl",
    )
    ap.add_argument("--seed", type=int, required=True)

    ap.add_argument("--repr_1", type=str, required=True)
    ap.add_argument("--repr_2", type=str, default=None)

    ap.add_argument("--model_type", type=str, required=True, choices=["gp", "rf"])
    ap.add_argument(
        "--strategy",
        type=str,
        default="entropy",
        help="AL acquisition used to reconstruct final surrogate: entropy/EI/UCB/greedy/random",
    )

    ap.add_argument("--n_initial", type=int, default=200)
    ap.add_argument("--n_iterations", type=int, default=15)
    ap.add_argument("--n_batch", type=int, default=50)

    ap.add_argument(
        "--gnn_train_round",
        action="store_true",
        default=False,
        help="If set and using GNN reps, retrain GNN each AL round.",
    )
    ap.add_argument("--gnn_epochs", type=int, default=50)
    ap.add_argument("--gnn_batch_size", type=int, default=50)

    ap.add_argument(
        "--candidates_xlsx",
        type=str,
        default="PO-0378448 REVISED_list100cpds.xlsx",
    )
    ap.add_argument("--candidates_smiles_col", type=str, default="SMILES")

    ap.add_argument(
        "--pool1600_csv",
        type=str,
        default=None,
        help="Optional pool file to remove candidates already in pool.",
    )
    ap.add_argument("--pool1600_smiles_col", type=str, default="Smiles")

    ap.add_argument("--topk", type=int, default=20)

    args = ap.parse_args()
    args.strategy = normalize_strategy(args.strategy)

    exp_dir = Path(args.exp_dir)
    trainval_pkl = exp_dir / "trainval_set.pkl"
    test_pkl = exp_dir / "test_set.pkl"

    if not trainval_pkl.exists():
        raise FileNotFoundError(f"Missing: {trainval_pkl}")

    if not test_pkl.exists():
        raise FileNotFoundError(f"Missing: {test_pkl}")

    trainval_set = pickle.load(open(trainval_pkl, "rb"))
    test_set = pickle.load(open(test_pkl, "rb"))

    repr_1 = args.repr_1
    repr_2 = args.repr_2

    uses_gnn = (repr_1 in GNN) or (repr_2 in GNN)

    print("=" * 80)
    print("POST-AL CONFIG")
    print(f"exp_dir              : {exp_dir}")
    print(f"repr_1               : {repr_1}")
    print(f"repr_2               : {repr_2}")
    print(f"model_type           : {args.model_type}")
    print(f"AL reconstruction    : {args.strategy}")
    print(f"gnn_train_round      : {args.gnn_train_round}")
    print(f"uses_gnn             : {uses_gnn}")
    print(f"n_initial            : {args.n_initial}")
    print(f"n_iterations         : {args.n_iterations}")
    print(f"n_batch              : {args.n_batch}")
    print(f"candidate file       : {args.candidates_xlsx}")
    print(f"candidate smiles col : {args.candidates_smiles_col}")
    print("=" * 80)

    if args.gnn_train_round and not uses_gnn:
        raise ValueError(
            "\nERROR: You passed --gnn_train_round, but neither repr_1 nor repr_2 is a GNN.\n"
            f"Current repr_1={repr_1}, repr_2={repr_2}\n"
            "This would silently run the non-GNN branch and finish quickly.\n"
            "For Chemprop+RDKit, use:\n"
            "  --repr_1 Chemprop --repr_2 rdkit\n"
        )

    if uses_gnn and repr_1 in NON_GNN and repr_2 is None:
        raise ValueError(
            "\nERROR: repr_1 is non-GNN and repr_2 is None, but a GNN run was expected.\n"
            "For Chemprop+RDKit, use:\n"
            "  --repr_1 Chemprop --repr_2 rdkit\n"
        )

    # ---------------------------------------------------------
    # Reconstruct final surrogate + PCA
    # ---------------------------------------------------------
    gnn_meta = None

    if (repr_1 in NON_GNN) and (repr_2 is None or repr_2 in NON_GNN):
        print("Running NON-GNN reconstruction branch.")

        sg_model, pca_model = reconstruct_final_surrogate_non_gnn(
            trainval_set=trainval_set,
            test_set=test_set,
            seed=args.seed,
            repr_1=repr_1,
            repr_2=repr_2,
            model_type=args.model_type,
            strategy=args.strategy,
            n_initial=args.n_initial,
            n_iterations=args.n_iterations,
            n_batch=args.n_batch,
        )

    else:
        print("Running GNN/FUSION reconstruction branch.")

        tmp_dir = exp_dir / "postAL_tmp_gnn"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        sg_model, pca_model, gnn_meta = reconstruct_final_surrogate_gnn(
            trainval_set=trainval_set,
            test_set=test_set,
            seed=args.seed,
            repr_1=repr_1,
            repr_2=repr_2,
            model_type=args.model_type,
            strategy=args.strategy,
            n_initial=args.n_initial,
            n_iterations=args.n_iterations,
            n_batch=args.n_batch,
            gnn_train_round=bool(args.gnn_train_round),
            gnn_epochs=args.gnn_epochs,
            gnn_batch_size=args.gnn_batch_size,
            save_dir=tmp_dir,
        )

    # ---------------------------------------------------------
    # Load candidates
    # ---------------------------------------------------------
    cand_path = Path(args.candidates_xlsx)

    if not cand_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {cand_path}")

    df_cand = load_table(cand_path)

    cand_smiles_col = find_smiles_col(df_cand, args.candidates_smiles_col)
    smiles_series = clean_smiles_series(df_cand[cand_smiles_col])

    df_cand = df_cand.loc[smiles_series.index].copy()
    df_cand[cand_smiles_col] = smiles_series.values
    df_cand = df_cand.drop_duplicates(subset=[cand_smiles_col]).reset_index(drop=True)

    print("=" * 80)
    print("CANDIDATE DATASET")
    print(f"Loaded candidates after cleaning/deduplication: {len(df_cand)}")
    print(f"SMILES column used: {cand_smiles_col}")
    print("=" * 80)

    if args.pool1600_csv is not None:
        pool_path = Path(args.pool1600_csv)

        if not pool_path.exists():
            raise FileNotFoundError(f"pool1600_csv not found: {pool_path}")

        df_pool = load_table(pool_path)
        pool_col = find_smiles_col(df_pool, args.pool1600_smiles_col)
        pool_smiles = set(clean_smiles_series(df_pool[pool_col]).tolist())

        before = len(df_cand)
        df_cand = df_cand[~df_cand[cand_smiles_col].isin(pool_smiles)].reset_index(drop=True)
        after = len(df_cand)

        print(f"Filtered candidates vs pool: {before} -> {after}")

    smiles = df_cand[cand_smiles_col].astype(str).tolist()
    candidate_samples = [{"smiles": s, "y": 0.0} for s in smiles]

    if len(candidate_samples) == 0:
        raise RuntimeError("No candidate molecules remain after cleaning/filtering.")

    # ---------------------------------------------------------
    # Candidate feature matrix
    # ---------------------------------------------------------
    if gnn_meta is None:
        rdkit_scaler = None

        if repr_1 == "rdkit" or repr_2 == "rdkit":
            rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set)

        def add_fixed_representation(samples, representation, rdkit_scaler=None):
            smiles_list_local = [s["smiles"] for s in samples]

            if representation == "ecfp":
                for item in samples:
                    fp = compute_ecfp(item["smiles"])
                    item["ecfp"] = None if fp is None else fp.astype(np.float32)

            elif representation == "rdkit":
                if rdkit_scaler is None:
                    raise ValueError("Need rdkit_scaler for rdkit descriptors.")

                mat = compute_rdkit_descriptors(smiles_list_local, scaler=rdkit_scaler)

                for item, vec in zip(samples, mat):
                    item["rdkit"] = vec.astype(np.float32)

            elif representation in ["chemberta", "molformer"]:
                tokenizer, model = get_pretrained_transformer(model=representation)
                model.eval()

                with torch.no_grad():
                    enc = tokenizer(smiles_list_local, padding=True, return_tensors="pt")
                    out = model(**enc)
                    reps = mean_pool_last_hidden(out.last_hidden_state, enc["attention_mask"])

                for item, vec in zip(samples, reps):
                    item[representation] = vec.astype(np.float32)

            elif representation == "unimol":
                from unimol_tools import UniMolRepr

                clf = UniMolRepr(
                    data_type="molecule",
                    remove_hs=False,
                    model_name="unimolv2",
                    model_size="164m",
                )

                unimol_repr = clf.get_repr(smiles_list_local, return_atomic_reprs=True)
                atoms_repr = unimol_repr["atomic_reprs"]
                atom_repr = [np.mean(arr, axis=0) for arr in atoms_repr]

                for item, vec in zip(samples, atom_repr):
                    item["unimol"] = vec.astype(np.float32)

            else:
                raise ValueError(f"Unknown fixed representation: {representation}")

        add_fixed_representation(candidate_samples, repr_1, rdkit_scaler=rdkit_scaler)

        if repr_2 is not None:
            add_fixed_representation(candidate_samples, repr_2, rdkit_scaler=rdkit_scaler)

        if repr_2 is None:
            X_cand = np.stack([s[repr_1] for s in candidate_samples], axis=0)
        else:
            X1 = np.stack([s[repr_1] for s in candidate_samples], axis=0)
            X2 = np.stack([s[repr_2] for s in candidate_samples], axis=0)
            X_cand = np.concatenate([X1, X2], axis=1)

    else:
        train_set, val_set = split_train_val(
            trainval_set,
            split="scaffold",
            val_ratio=0.2,
            seed=args.seed,
        )

        tmp_dir = exp_dir / "postAL_tmp_gnn"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        X_cand = candidates_gnn_embeddings(
            candidate_samples=candidate_samples,
            gnn_meta=gnn_meta,
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
            save_dir=tmp_dir,
            seed=args.seed,
            trainval_set_for_scaler=trainval_set,
        )

    # ---------------------------------------------------------
    # PCA + prediction + entropy ranking
    # ---------------------------------------------------------
    expected_dim = getattr(pca_model, "n_features_in_", X_cand.shape[1])

    if X_cand.shape[1] != expected_dim:
        raise RuntimeError(
            f"Feature dimension mismatch BEFORE PCA: X_cand has {X_cand.shape[1]} features, "
            f"PCA expects {expected_dim}."
        )

    X_cand_pca = pca_model.transform(X_cand)
    mean, std = predict_mean_std(args.model_type, sg_model, X_cand_pca)

    std_safe = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std_safe**2)

    print("=" * 80)
    print("CANDIDATE SCORING DIAGNOSTICS")
    print(f"Number of candidates scored : {len(df_cand)}")
    print(f"X_cand shape                : {X_cand.shape}")
    print(f"PCA input expected dim      : {expected_dim}")
    print(f"PCA output shape            : {X_cand_pca.shape}")
    print(f"pred_mean min/max           : {np.min(mean):.8f} / {np.max(mean):.8f}")
    print(f"pred_std min/max            : {np.min(std):.12f} / {np.max(std):.12f}")
    print(f"entropy min/max             : {np.min(entropy):.12f} / {np.max(entropy):.12f}")
    print(f"unique pred_std values      : {len(np.unique(np.round(std, 12)))}")
    print(f"unique entropy values       : {len(np.unique(np.round(entropy, 12)))}")
    print("=" * 80)

    if len(np.unique(np.round(entropy, 12))) <= 1:
        raise RuntimeError(
            "All entropy values are identical after rounding. "
            "Sorting by entropy would preserve the original input order, which explains why "
            "you were getting the first 20 compounds from the candidate file."
        )

    df_out = df_cand.copy()
    df_out["pred_mean"] = mean
    df_out["pred_std"] = std
    df_out["entropy"] = entropy

    df_ranked = df_out.sort_values(
        "entropy",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    topk = min(args.topk, len(df_ranked))

    out_dir = exp_dir / "postAL_entropy_selection"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_all = out_dir / f"candidates_scored_all_seed{args.seed}.csv"
    out_top = out_dir / f"candidates_top{topk}_entropy_seed{args.seed}.csv"

    df_ranked.to_csv(out_all, index=False)
    df_ranked.head(topk).to_csv(out_top, index=False)

    print("Top entropy values:")
    print(df_ranked[["entropy", "pred_std", "pred_mean"]].head(topk))

    print("Saved:", out_all)
    print("Saved:", out_top)
    print("Done: selected top candidates by entropy.")


if __name__ == "__main__":
    main()



# """
# postAL_entropy_selection.py

# Robust post-AL entropy ranking script that avoids:
# - openpyxl Excel dependency surprises (gives clear message)
# - PyG sec_repr attribute crashes
# - PCA dimension mismatches (manual fusion guarantees same D)

# Key idea:
# - If using GNN reps (Chemprop/AttentiveFP) and fusion is requested with a NON_GNN repr,
#   we DO NOT rely on PyG Data.sec_repr.
#   Instead:
#     1) train GNN with sec_repr=None to get GNN embeddings
#     2) compute fixed features separately from smiles
#     3) concatenate -> fused feature vectors (consistent for train/val/test/candidates)
# """

# import argparse
# import pickle
# from pathlib import Path
# import numpy as np
# import pandas as pd

# from sklearn.decomposition import PCA
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import RBF, WhiteKernel
# from sklearn.ensemble import RandomForestRegressor

# import torch

# from data_tools.dataset import (
#     split_train_val,
#     compute_ecfp,
#     compute_rdkit_descriptors,
#     get_pretrained_transformer,
#     mean_pool_last_hidden,
# )
# from utils.helpers import get_Xy, get_fuse_Xy
# from utils.GNN_utils import build_pyg_dataset
# from acquisition.acq_func import (
#     acquisition_random,
#     acquisition_greedy,
#     acquisition_ucb,
#     acquisition_ei,
#     acquisition_entropy,
# )
# from model.AL_pipeline import rf_predict_mean_std
# from model.GNN_pipeline import run_GNN, run_GNN_on_round


# NON_GNN = ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]
# GNN = ["Chemprop", "AttentiveFP"]


# # ---------------------------------------------------------
# # IO helpers
# # ---------------------------------------------------------
# def load_table(path: Path) -> pd.DataFrame:
#     suf = path.suffix.lower()
#     if suf in [".xlsx", ".xls"]:
#         try:
#             return pd.read_excel(path)
#         except ImportError as e:
#             raise ImportError(
#                 "Reading .xlsx requires 'openpyxl' in this environment.\n"
#                 "Options:\n"
#                 "  (A) Convert the Excel file to CSV once and pass --candidates_xlsx your.csv\n"
#                 "  (B) Install openpyxl: conda install -n GNN openpyxl  (or pip install openpyxl)\n"
#                 f"Original error: {e}"
#             )
#     if suf in [".csv", ".tsv"]:
#         return pd.read_csv(path, sep="\t" if suf == ".tsv" else ",")
#     raise ValueError(f"Unsupported file type: {path}")


# def find_smiles_col(df: pd.DataFrame, preferred: str) -> str:
#     if preferred and preferred in df.columns:
#         return preferred
#     for c in ["SMILES", "Smiles", "smiles", "SMILE", "canonical_smiles", "Canonical_SMILES"]:
#         if c in df.columns:
#             return c
#     raise ValueError(f"Could not find a SMILES column. Columns: {list(df.columns)}")


# def clean_smiles_series(s: pd.Series) -> pd.Series:
#     s = s.dropna().astype(str).str.strip()
#     s = s[s != ""]
#     return s


# def normalize_strategy(s: str) -> str:
#     if s is None:
#         return "entropy"
#     s = str(s).strip()
#     mapping = {
#         "EI": "EI", "ei": "EI",
#         "UCB": "UCB", "ucb": "UCB",
#         "greedy": "greedy",
#         "random": "random",
#         "entropy": "entropy", "Entropy": "entropy",
#     }
#     if s in mapping:
#         return mapping[s]
#     key = s.lower()
#     if key in mapping:
#         return mapping[key]
#     raise ValueError(f"Unknown strategy: {s}. Use: entropy/EI/UCB/greedy/random")


# # ---------------------------------------------------------
# # Surrogate training (mirrors AL_pipeline.py)
# # ---------------------------------------------------------
# def train_surrogate_model(
#     X_train, X_val, y_train, y_val,
#     model_type, n_components=50,
#     subset_size=None, random_state=42
# ):
#     subset_size = len(X_train) if subset_size is None else subset_size
#     if len(X_train) > subset_size:
#         idx = np.random.choice(len(X_train), subset_size, replace=False)
#         X_train_sub = X_train[idx]
#         y_train_sub = y_train[idx]
#     else:
#         X_train_sub, y_train_sub = X_train, y_train

#     pca = PCA(n_components=min(n_components, X_train_sub.shape[1]), random_state=random_state)
#     X_train_pca = pca.fit_transform(X_train_sub)
#     X_val_pca = pca.transform(X_val)

#     if model_type == "gp":
#         kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0)
#         sg_model = GaussianProcessRegressor(
#             kernel=kernel,
#             n_restarts_optimizer=3,
#             random_state=random_state,
#             alpha=1e-3
#         )
#     elif model_type == "rf":
#         sg_model = RandomForestRegressor(
#             n_estimators=300,
#             max_depth=None,
#             random_state=random_state,
#             n_jobs=-1,
#         )
#     else:
#         raise ValueError(f"Unknown model_type: {model_type}")

#     sg_model.fit(X_train_pca, y_train_sub)
#     y_val_pred = sg_model.predict(X_val_pca)
#     return sg_model, pca, y_val_pred


# def predict_mean_std(model_type, sg_model, X_pca):
#     if model_type == "gp":
#         mean, std = sg_model.predict(X_pca, return_std=True)
#         return np.asarray(mean).ravel(), np.asarray(std).ravel()
#     elif model_type == "rf":
#         mean, std = rf_predict_mean_std(sg_model, X_pca)
#         return np.asarray(mean).ravel(), np.asarray(std).ravel()
#     else:
#         raise ValueError(f"Unknown model_type: {model_type}")


# # ---------------------------------------------------------
# # Fixed feature computation (manual fusion)
# # ---------------------------------------------------------
# def fit_rdkit_scaler_from_trainval(trainval_set):
#     smiles = [s["smiles"] for s in trainval_set]
#     _, scaler = compute_rdkit_descriptors(smiles, scaler=None)
#     return scaler


# def fixed_features_from_smiles(
#     smiles_list,
#     representation,
#     rdkit_scaler=None,
#     _transformer_cache=None,
# ):
#     """
#     Returns: np.ndarray shape (N, D)
#     """
#     if representation == "ecfp":
#         feats = []
#         for smi in smiles_list:
#             fp = compute_ecfp(smi)
#             if fp is None:
#                 raise ValueError(f"Invalid SMILES for ECFP: {smi}")
#             feats.append(fp.astype(np.float32))
#         return np.stack(feats, axis=0)

#     if representation == "rdkit":
#         if rdkit_scaler is None:
#             raise ValueError("rdkit_scaler required for rdkit descriptors.")
#         mat = compute_rdkit_descriptors(smiles_list, scaler=rdkit_scaler)
#         return np.asarray(mat, dtype=np.float32)

#     if representation in ["chemberta", "molformer"]:
#         if _transformer_cache is None:
#             _transformer_cache = {}
#         if representation not in _transformer_cache:
#             tokenizer, model = get_pretrained_transformer(model=representation)
#             model.eval()
#             _transformer_cache[representation] = (tokenizer, model)
#         tokenizer, model = _transformer_cache[representation]

#         with torch.no_grad():
#             enc = tokenizer(smiles_list, padding=True, return_tensors="pt")
#             out = model(**enc)
#             reps = mean_pool_last_hidden(out.last_hidden_state, enc["attention_mask"])
#         return np.asarray(reps, dtype=np.float32)

#     if representation == "unimol":
#         from unimol_tools import UniMolRepr
#         clf = UniMolRepr(
#             data_type='molecule',
#             remove_hs=False,
#             model_name='unimolv2',
#             model_size='164m',
#         )
#         unimol_repr = clf.get_repr(smiles_list, return_atomic_reprs=True)
#         atoms_repr = unimol_repr['atomic_reprs']
#         pooled = [np.mean(arr, axis=0) for arr in atoms_repr]
#         return np.asarray(pooled, dtype=np.float32)

#     raise ValueError(f"Unknown fixed representation: {representation}")


# def fuse_features(X_gnn, smiles_list, sec_repr, rdkit_scaler=None, transformer_cache=None):
#     """
#     Concatenate: [GNN_embedding | fixed(sec_repr)]
#     """
#     X_sec = fixed_features_from_smiles(
#         smiles_list,
#         sec_repr,
#         rdkit_scaler=rdkit_scaler,
#         _transformer_cache=transformer_cache,
#     )
#     if X_gnn.shape[0] != X_sec.shape[0]:
#         raise RuntimeError(f"Fusion shape mismatch: X_gnn {X_gnn.shape} vs X_sec {X_sec.shape}")
#     return np.concatenate([X_gnn, X_sec], axis=1)


# # ---------------------------------------------------------
# # Reconstruct final surrogate (non-GNN)
# # ---------------------------------------------------------
# def reconstruct_final_surrogate_non_gnn(
#     trainval_set, test_set,
#     seed, repr_1, repr_2,
#     model_type, strategy,
#     n_initial, n_iterations, n_batch,
# ):
#     train_set, val_set = split_train_val(trainval_set, split="scaffold", val_ratio=0.2, seed=seed)

#     if repr_1 in NON_GNN and repr_2 is None:
#         X_pool, y_pool, _ = get_Xy(train_set, repr_1, return_smiles=True)
#         X_val, y_val = get_Xy(val_set, repr_1)
#     elif repr_1 in NON_GNN and repr_2 in NON_GNN:
#         X_pool, y_pool, _ = get_fuse_Xy(train_set, repr_1, repr_2, return_smiles=True)
#         X_val, y_val = get_fuse_Xy(val_set, repr_1, repr_2)
#     else:
#         raise ValueError("Non-GNN reconstruction called with invalid reprs.")

#     np.random.seed(seed)
#     init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
#     labeled_idx = list(init_idx)
#     unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

#     last_sg, last_pca = None, None

#     for it in range(n_iterations):
#         X_train_al = X_pool[labeled_idx]
#         y_train_al = y_pool[labeled_idx]

#         sg_model, pca_model, _ = train_surrogate_model(
#             X_train=X_train_al, X_val=X_val,
#             y_train=y_train_al, y_val=y_val,
#             model_type=model_type,
#             n_components=min(50, X_train_al.shape[1]),
#             random_state=seed + it
#         )
#         last_sg, last_pca = sg_model, pca_model

#         if len(unlabeled_idx) == 0:
#             break

#         X_unl = X_pool[unlabeled_idx]
#         X_unl_pca = pca_model.transform(X_unl)
#         mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

#         y_best = np.min(y_train_al) if strategy == "EI" else None

#         if strategy == "random":
#             new_idx = acquisition_random(unlabeled_idx, n_batch)
#         elif strategy == "greedy":
#             new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
#         elif strategy == "UCB":
#             new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
#         elif strategy == "EI":
#             new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
#         elif strategy == "entropy":
#             new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
#         else:
#             raise ValueError(f"Unknown strategy: {strategy}")

#         labeled_idx.extend(new_idx)
#         unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

#     if last_sg is None or last_pca is None:
#         raise RuntimeError("Failed to reconstruct final surrogate.")
#     return last_sg, last_pca


# # ---------------------------------------------------------
# # Reconstruct final surrogate (GNN and/or fusion) — MANUAL FUSION
# # ---------------------------------------------------------
# def reconstruct_final_surrogate_gnn(
#     trainval_set, test_set,
#     seed, repr_1, repr_2,
#     model_type, strategy,
#     n_initial, n_iterations, n_batch,
#     gnn_train_round: bool,
#     gnn_epochs: int,
#     gnn_batch_size: int,
#     save_dir: Path,
# ):
#     train_set, val_set = split_train_val(trainval_set, split="scaffold", val_ratio=0.2, seed=seed)

#     # Determine gnn_repr and (optional) sec_repr
#     if repr_1 in GNN and (repr_2 is None):
#         gnn_repr = repr_1
#         sec_repr = None
#     elif (repr_1 in GNN and repr_2 in NON_GNN) or (repr_2 in GNN and repr_1 in NON_GNN):
#         gnn_repr = repr_1 if repr_1 in GNN else repr_2
#         sec_repr = repr_2 if gnn_repr == repr_1 else repr_1
#     else:
#         raise ValueError(f"Invalid GNN repr combo: repr_1={repr_1}, repr_2={repr_2}")

#     # We'll never pass sec_repr into PyG to avoid sec_repr crashes.
#     # If fusion is desired, we do it manually from SMILES after embeddings.
#     do_manual_fusion = (sec_repr is not None)

#     rdkit_scaler = None
#     if do_manual_fusion and sec_repr == "rdkit":
#         rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set)

#     transformer_cache = {}

#     train_list = build_pyg_dataset(train_set)
#     val_list = build_pyg_dataset(val_set)
#     test_list = build_pyg_dataset(test_set)

#     train_smiles = [s["smiles"] for s in train_set]
#     val_smiles = [s["smiles"] for s in val_set]
#     test_smiles = [s["smiles"] for s in test_set]

#     # Mode 1: Train GNN once then AL on embeddings (and manual fusion if needed)
#     if not gnn_train_round:
#         X_pool_gnn, y_pool, X_val_gnn, y_val, X_test_gnn, y_test = run_GNN(
#             train_list, val_list, test_list,
#             save_dir=str(save_dir),
#             GNN=gnn_repr,
#             epochs=gnn_epochs,
#             batch_size=gnn_batch_size,
#             seed=seed,
#             sec_repr=None,
#         )

#         if do_manual_fusion:
#             X_pool = fuse_features(X_pool_gnn, train_smiles, sec_repr, rdkit_scaler, transformer_cache)
#             X_val = fuse_features(X_val_gnn, val_smiles, sec_repr, rdkit_scaler, transformer_cache)
#             # X_test not needed for reconstruction, but kept for completeness
#         else:
#             X_pool, X_val = X_pool_gnn, X_val_gnn

#         np.random.seed(seed)
#         init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
#         labeled_idx = list(init_idx)
#         unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

#         last_sg, last_pca = None, None

#         for it in range(n_iterations):
#             X_train_al = X_pool[labeled_idx]
#             y_train_al = y_pool[labeled_idx]

#             sg_model, pca_model, _ = train_surrogate_model(
#                 X_train=X_train_al, X_val=X_val,
#                 y_train=y_train_al, y_val=y_val,
#                 model_type=model_type,
#                 n_components=min(50, X_train_al.shape[1]),
#                 random_state=seed + it
#             )
#             last_sg, last_pca = sg_model, pca_model

#             if len(unlabeled_idx) == 0:
#                 break

#             X_unl = X_pool[unlabeled_idx]
#             X_unl_pca = pca_model.transform(X_unl)
#             mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

#             y_best = np.min(y_train_al) if strategy == "EI" else None

#             if strategy == "random":
#                 new_idx = acquisition_random(unlabeled_idx, n_batch)
#             elif strategy == "greedy":
#                 new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
#             elif strategy == "UCB":
#                 new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
#             elif strategy == "EI":
#                 new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
#             elif strategy == "entropy":
#                 new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
#             else:
#                 raise ValueError(f"Unknown strategy: {strategy}")

#             labeled_idx.extend(new_idx)
#             unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

#         if last_sg is None or last_pca is None:
#             raise RuntimeError("Failed to reconstruct final surrogate (GNN no-retrain).")

#         return last_sg, last_pca, {
#             "mode": "gnn_once",
#             "gnn_repr": gnn_repr,
#             "sec_repr": sec_repr,                # may be None
#             "manual_fusion": bool(do_manual_fusion),
#             "rdkit_needed": bool(sec_repr == "rdkit") if sec_repr else False,
#             "epochs": gnn_epochs,
#             "batch_size": gnn_batch_size,
#         }

#     # Mode 2: retrain GNN each AL round
#     np.random.seed(seed)
#     init_idx = np.random.choice(len(train_list), n_initial, replace=False)
#     labeled_idx = list(init_idx)
#     unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

#     last_sg, last_pca = None, None

#     for it in range(n_iterations):
#         X_pool_gnn, y_pool, X_val_gnn, y_val, X_test_gnn, y_test = run_GNN_on_round(
#             train_list_org=train_list,
#             val_list_org=val_list,
#             test_list_org=test_list,
#             labeled_idx=labeled_idx,
#             save_dir=str(save_dir),
#             GNN=gnn_repr,
#             epochs=gnn_epochs,
#             batch_size=gnn_batch_size,
#             seed=seed,
#             sec_repr=None,
#         )

#         if do_manual_fusion:
#             X_pool = fuse_features(X_pool_gnn, train_smiles, sec_repr, rdkit_scaler, transformer_cache)
#             X_val = fuse_features(X_val_gnn, val_smiles, sec_repr, rdkit_scaler, transformer_cache)
#         else:
#             X_pool, X_val = X_pool_gnn, X_val_gnn

#         X_train_al = X_pool[labeled_idx]
#         y_train_al = y_pool[labeled_idx]

#         sg_model, pca_model, _ = train_surrogate_model(
#             X_train=X_train_al, X_val=X_val,
#             y_train=y_train_al, y_val=y_val,
#             model_type=model_type,
#             n_components=min(50, X_train_al.shape[1]),
#             random_state=seed + it
#         )
#         last_sg, last_pca = sg_model, pca_model

#         if len(unlabeled_idx) == 0:
#             break

#         X_unl = X_pool[unlabeled_idx]
#         X_unl_pca = pca_model.transform(X_unl)
#         mean, std = predict_mean_std(model_type, sg_model, X_unl_pca)

#         y_best = np.min(y_train_al) if strategy == "EI" else None

#         if strategy == "random":
#             new_idx = acquisition_random(unlabeled_idx, n_batch)
#         elif strategy == "greedy":
#             new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
#         elif strategy == "UCB":
#             new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
#         elif strategy == "EI":
#             new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
#         elif strategy == "entropy":
#             new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
#         else:
#             raise ValueError(f"Unknown strategy: {strategy}")

#         labeled_idx.extend(new_idx)
#         unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

#     if last_sg is None or last_pca is None:
#         raise RuntimeError("Failed to reconstruct final surrogate (GNN retrain).")

#     return last_sg, last_pca, {
#         "mode": "gnn_retrain",
#         "gnn_repr": gnn_repr,
#         "sec_repr": sec_repr,
#         "manual_fusion": bool(do_manual_fusion),
#         "rdkit_needed": bool(sec_repr == "rdkit") if sec_repr else False,
#         "epochs": gnn_epochs,
#         "batch_size": gnn_batch_size,
#         "final_labeled_idx": np.array(labeled_idx, dtype=int),
#     }


# # ---------------------------------------------------------
# # Candidate embeddings for GNN (consistent with reconstruction)
# # ---------------------------------------------------------
# def candidates_gnn_embeddings(
#     candidate_samples,
#     gnn_meta: dict,
#     train_set, val_set, test_set,
#     save_dir: Path,
#     seed: int,
#     trainval_set_for_scaler,
# ):
#     gnn_repr = gnn_meta["gnn_repr"]
#     sec_repr = gnn_meta.get("sec_repr", None)
#     manual_fusion = bool(gnn_meta.get("manual_fusion", False))
#     epochs = int(gnn_meta["epochs"])
#     batch_size = int(gnn_meta["batch_size"])

#     # Always build PyG without sec_repr (prevents sec_repr crash)
#     train_list = build_pyg_dataset(train_set)
#     val_list = build_pyg_dataset(val_set)
#     cand_list = build_pyg_dataset(candidate_samples)

#     train_smiles = [s["smiles"] for s in train_set]
#     val_smiles = [s["smiles"] for s in val_set]
#     cand_smiles = [s["smiles"] for s in candidate_samples]

#     rdkit_scaler = None
#     if manual_fusion and sec_repr == "rdkit":
#         rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set_for_scaler)
#     transformer_cache = {}

#     if gnn_meta["mode"] == "gnn_once":
#         X_pool_gnn, y_pool, X_val_gnn, y_val, X_cand_gnn, y_cand = run_GNN(
#             train_list, val_list, cand_list,
#             save_dir=str(save_dir),
#             GNN=gnn_repr,
#             epochs=epochs,
#             batch_size=batch_size,
#             seed=seed,
#             sec_repr=None,
#         )
#         if manual_fusion and sec_repr is not None:
#             X_cand = fuse_features(X_cand_gnn, cand_smiles, sec_repr, rdkit_scaler, transformer_cache)
#         else:
#             X_cand = X_cand_gnn
#         return X_cand

#     elif gnn_meta["mode"] == "gnn_retrain":
#         labeled_idx = gnn_meta["final_labeled_idx"]
#         X_pool_gnn, y_pool, X_val_gnn, y_val, X_cand_gnn, y_cand = run_GNN_on_round(
#             train_list_org=train_list,
#             val_list_org=val_list,
#             test_list_org=cand_list,
#             labeled_idx=list(labeled_idx),
#             save_dir=str(save_dir),
#             GNN=gnn_repr,
#             epochs=epochs,
#             batch_size=batch_size,
#             seed=seed,
#             sec_repr=None,
#         )
#         if manual_fusion and sec_repr is not None:
#             X_cand = fuse_features(X_cand_gnn, cand_smiles, sec_repr, rdkit_scaler, transformer_cache)
#         else:
#             X_cand = X_cand_gnn
#         return X_cand

#     else:
#         raise ValueError(f"Unknown gnn mode: {gnn_meta['mode']}")


# # ---------------------------------------------------------
# # Main
# # ---------------------------------------------------------
# def main():
#     ap = argparse.ArgumentParser()

#     ap.add_argument("--exp_dir", type=str, required=True,
#                     help="Experiment folder containing trainval_set.pkl and test_set.pkl")
#     ap.add_argument("--seed", type=int, required=True)

#     ap.add_argument("--repr_1", type=str, required=True)
#     ap.add_argument("--repr_2", type=str, default=None)

#     ap.add_argument("--model_type", type=str, required=True, choices=["gp", "rf"])
#     ap.add_argument("--strategy", type=str, default="entropy",
#                     help="AL acquisition used to reconstruct final surrogate (entropy/EI/UCB/greedy/random)")

#     ap.add_argument("--n_initial", type=int, default=200)
#     ap.add_argument("--n_iterations", type=int, default=15)
#     ap.add_argument("--n_batch", type=int, default=50)

#     ap.add_argument("--gnn_train_round", action="store_true", default=False,
#                     help="If set and using GNN reps, retrain GNN each AL round (like *_gnn_retrain runs)")
#     ap.add_argument("--gnn_epochs", type=int, default=50)
#     ap.add_argument("--gnn_batch_size", type=int, default=50)

#     ap.add_argument("--candidates_xlsx", type=str, default="PO-0378448 REVISED_list100cpds.xlsx")
#     ap.add_argument("--candidates_smiles_col", type=str, default="SMILES")

#     ap.add_argument("--pool1600_csv", type=str, default=None,
#                     help="Optional: 'PhD paper data with SMILES.csv' to remove candidates already in pool")
#     ap.add_argument("--pool1600_smiles_col", type=str, default="Smiles")

#     ap.add_argument("--topk", type=int, default=20)
#     args = ap.parse_args()

#     args.strategy = normalize_strategy(args.strategy)

#     exp_dir = Path(args.exp_dir)
#     trainval_pkl = exp_dir / "trainval_set.pkl"
#     test_pkl = exp_dir / "test_set.pkl"

#     if not trainval_pkl.exists():
#         raise FileNotFoundError(f"Missing: {trainval_pkl}")
#     if not test_pkl.exists():
#         raise FileNotFoundError(f"Missing: {test_pkl}")

#     trainval_set = pickle.load(open(trainval_pkl, "rb"))
#     test_set = pickle.load(open(test_pkl, "rb"))

#     repr_1, repr_2 = args.repr_1, args.repr_2

#     # ---------------------------------------------------------
#     # Reconstruct FINAL surrogate + PCA
#     # ---------------------------------------------------------
#     gnn_meta = None
#     if (repr_1 in NON_GNN) and (repr_2 is None or repr_2 in NON_GNN):
#         sg_model, pca_model = reconstruct_final_surrogate_non_gnn(
#             trainval_set=trainval_set,
#             test_set=test_set,
#             seed=args.seed,
#             repr_1=repr_1,
#             repr_2=repr_2,
#             model_type=args.model_type,
#             strategy=args.strategy,
#             n_initial=args.n_initial,
#             n_iterations=args.n_iterations,
#             n_batch=args.n_batch,
#         )
#     else:
#         tmp_dir = exp_dir / "postAL_tmp_gnn"
#         tmp_dir.mkdir(parents=True, exist_ok=True)

#         sg_model, pca_model, gnn_meta = reconstruct_final_surrogate_gnn(
#             trainval_set=trainval_set,
#             test_set=test_set,
#             seed=args.seed,
#             repr_1=repr_1,
#             repr_2=repr_2,
#             model_type=args.model_type,
#             strategy=args.strategy,
#             n_initial=args.n_initial,
#             n_iterations=args.n_iterations,
#             n_batch=args.n_batch,
#             gnn_train_round=bool(args.gnn_train_round),
#             gnn_epochs=args.gnn_epochs,
#             gnn_batch_size=args.gnn_batch_size,
#             save_dir=tmp_dir,
#         )

#     # ---------------------------------------------------------
#     # Load candidates + clean + optional filter
#     # ---------------------------------------------------------
#     cand_path = Path(args.candidates_xlsx)
#     if not cand_path.exists():
#         raise FileNotFoundError(f"Candidates file not found: {cand_path}")

#     df_cand = load_table(cand_path)

#     cand_smiles_col = find_smiles_col(df_cand, args.candidates_smiles_col)
#     smiles_series = clean_smiles_series(df_cand[cand_smiles_col])

#     df_cand = df_cand.loc[smiles_series.index].copy()
#     df_cand[cand_smiles_col] = smiles_series.values
#     df_cand = df_cand.drop_duplicates(subset=[cand_smiles_col]).reset_index(drop=True)

#     if args.pool1600_csv is not None:
#         pool_path = Path(args.pool1600_csv)
#         if not pool_path.exists():
#             raise FileNotFoundError(f"pool1600_csv not found: {pool_path}")
#         df_pool = load_table(pool_path) if pool_path.suffix.lower() in [".csv", ".tsv"] else pd.read_csv(pool_path)
#         pool_col = find_smiles_col(df_pool, args.pool1600_smiles_col)
#         pool_smiles = set(clean_smiles_series(df_pool[pool_col]).tolist())
#         before = len(df_cand)
#         df_cand = df_cand[~df_cand[cand_smiles_col].isin(pool_smiles)].reset_index(drop=True)
#         after = len(df_cand)
#         print(f"Filtered candidates vs 1600 pool: {before} -> {after}")

#     smiles = df_cand[cand_smiles_col].astype(str).tolist()
#     candidate_samples = [{"smiles": s, "y": 0.0} for s in smiles]

#     # ---------------------------------------------------------
#     # Candidate feature matrix (MUST match PCA input dimension)
#     # ---------------------------------------------------------
#     if gnn_meta is None:
#         rdkit_scaler = None
#         if repr_1 == "rdkit" or repr_2 == "rdkit":
#             rdkit_scaler = fit_rdkit_scaler_from_trainval(trainval_set)

#         # reuse your existing fixed pipeline for non-GNN
#         # (compute into dict fields then stack)
#         def add_fixed_representation(samples, representation, rdkit_scaler=None):
#             smiles_list_local = [s["smiles"] for s in samples]

#             if representation == "ecfp":
#                 for item in samples:
#                     fp = compute_ecfp(item["smiles"])
#                     item["ecfp"] = None if fp is None else fp.astype(np.float32)

#             elif representation == "rdkit":
#                 if rdkit_scaler is None:
#                     raise ValueError("Need rdkit_scaler for rdkit descriptors.")
#                 mat = compute_rdkit_descriptors(smiles_list_local, scaler=rdkit_scaler)
#                 for item, vec in zip(samples, mat):
#                     item["rdkit"] = vec.astype(np.float32)

#             elif representation in ["chemberta", "molformer"]:
#                 tokenizer, model = get_pretrained_transformer(model=representation)
#                 model.eval()
#                 with torch.no_grad():
#                     enc = tokenizer(smiles_list_local, padding=True, return_tensors="pt")
#                     out = model(**enc)
#                     reps = mean_pool_last_hidden(out.last_hidden_state, enc["attention_mask"])
#                 for item, vec in zip(samples, reps):
#                     item[representation] = vec.astype(np.float32)

#             elif representation == "unimol":
#                 from unimol_tools import UniMolRepr
#                 clf = UniMolRepr(
#                     data_type='molecule',
#                     remove_hs=False,
#                     model_name='unimolv2',
#                     model_size='164m',
#                 )
#                 unimol_repr = clf.get_repr(smiles_list_local, return_atomic_reprs=True)
#                 atoms_repr = unimol_repr['atomic_reprs']
#                 atom_repr = [np.mean(arr, axis=0) for arr in atoms_repr]
#                 for item, vec in zip(samples, atom_repr):
#                     item["unimol"] = vec.astype(np.float32)

#             else:
#                 raise ValueError(f"Unknown fixed representation: {representation}")

#         add_fixed_representation(candidate_samples, repr_1, rdkit_scaler=rdkit_scaler)
#         if repr_2 is not None:
#             add_fixed_representation(candidate_samples, repr_2, rdkit_scaler=rdkit_scaler)

#         if repr_2 is None:
#             X_cand = np.stack([s[repr_1] for s in candidate_samples], axis=0)
#         else:
#             X1 = np.stack([s[repr_1] for s in candidate_samples], axis=0)
#             X2 = np.stack([s[repr_2] for s in candidate_samples], axis=0)
#             X_cand = np.concatenate([X1, X2], axis=1)

#     else:
#         train_set, val_set = split_train_val(trainval_set, split="scaffold", val_ratio=0.2, seed=args.seed)

#         tmp_dir = exp_dir / "postAL_tmp_gnn"
#         tmp_dir.mkdir(parents=True, exist_ok=True)

#         X_cand = candidates_gnn_embeddings(
#             candidate_samples=candidate_samples,
#             gnn_meta=gnn_meta,
#             train_set=train_set,
#             val_set=val_set,
#             test_set=test_set,
#             save_dir=tmp_dir,
#             seed=args.seed,
#             trainval_set_for_scaler=trainval_set,
#         )

#     # ---------------------------------------------------------
#     # PCA + uncertainty + entropy selection
#     # ---------------------------------------------------------
#     # Guardrail: enforce dimensional consistency early with a clear message
#     if X_cand.shape[1] != getattr(pca_model, "n_features_in_", X_cand.shape[1]):
#         raise RuntimeError(
#             f"Feature dimension mismatch BEFORE PCA: X_cand has {X_cand.shape[1]} features, "
#             f"PCA expects {pca_model.n_features_in_}. "
#             "This should not happen with manual fusion enabled—please paste repr_1/repr_2 used and the printed meta."
#         )

#     X_cand_pca = pca_model.transform(X_cand)
#     mean, std = predict_mean_std(args.model_type, sg_model, X_cand_pca)

#     std_safe = np.maximum(std, 1e-9)
#     entropy = 0.5 * np.log(2 * np.pi * np.e * std_safe**2)

#     df_out = df_cand.copy()
#     df_out["pred_mean"] = mean
#     df_out["pred_std"] = std
#     df_out["entropy"] = entropy

#     df_ranked = df_out.sort_values("entropy", ascending=False).reset_index(drop=True)

#     topk = min(args.topk, len(df_ranked))
#     out_dir = exp_dir / "postAL_entropy_selection"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     out_all = out_dir / f"candidates_scored_all_seed{args.seed}.csv"
#     out_top = out_dir / f"candidates_top{topk}_entropy_seed{args.seed}.csv"

#     df_ranked.to_csv(out_all, index=False)
#     df_ranked.head(topk).to_csv(out_top, index=False)

#     print("Saved:", out_all)
#     print("Saved:", out_top)
#     print("✅ Done: selected top candidates for model improvement via entropy.")


# if __name__ == "__main__":
#     main()
