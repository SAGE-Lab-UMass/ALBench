import os
import random
import torch
import numpy as np
import pandas as pd


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)


def get_Xy(sample_list, representation, return_smiles=False):
    X = np.stack([s[representation] for s in sample_list], axis=0)
    y = np.array([s["y"] for s in sample_list], dtype=float)
    if return_smiles:
        smiles = [s["smiles"] for s in sample_list]
        smiles = pd.Series(smiles)
        return X, y, smiles
    return X, y


def get_fuse_Xy(sample_list, repr_1, repr_2, return_smiles=False):
    """
    X = concat([sample[repr_1], sample[repr_2]], axis=1), y = sample['y']
    """
    if any(repr_k not in sample_list[0] for repr_k in [repr_1, repr_2]):
        missing = [k for k in [repr_1, repr_2] if k not in sample_list[0]]
        raise KeyError(f"Missing representations in samples: {missing}. "
                       "Make sure dataset builder added them.")

    X1 = np.stack([s[repr_1] for s in sample_list], axis=0)
    X2 = np.stack([s[repr_2] for s in sample_list], axis=0)
    X = np.concatenate([X1, X2], axis=1)
    y = np.array([s["y"] for s in sample_list], dtype=float)
    if return_smiles:
        smiles = [s["smiles"] for s in sample_list]
        smiles = pd.Series(smiles)
        return X, y, smiles
    return X, y


def summarize_single_history(history):
    """
    Input: history of run_gp_active_learning (list of dict)
    Output: the best val/test metrics
    """
    val_rmse = np.array([h["RMSE_val"] for h in history])
    val_r2 = np.array([h["R2_val"] for h in history])
    test_rmse = np.array([h["RMSE_test"] for h in history])
    test_r2 = np.array([h["R2_test"] for h in history])
    retrieval_rate_test = np.array([h["retrieval_rate_test"] for h in history]) if "retrieval_rate_test" in history[0] else np.array([0.0 for _ in history])
    top_retrieval = np.array([h["top_retrieval"] for h in history]) if "top_retrieval" in history[0] else np.array([0.0 for _ in history])
    scaffold_retrieval = np.array([h["scaffold_retrieval"] for h in history]) if "scaffold_retrieval" in history[0] else np.array([0.0 for _ in history])

    summary = {
        # val
        "RMSE_val_best": float(val_rmse.min()),
        "R2_val_best": float(val_r2.max()),
        # test
        "RMSE_test_best": float(test_rmse.min()),
        "R2_test_best": float(test_r2.max()),
        "Retrieval_Rate_best": float(retrieval_rate_test.max()),
        # AL
        "top_retrieval": float(top_retrieval.max()),
        "scaffold_retrieval": float(scaffold_retrieval.max()),
    }

    print(
        f"Val R²={summary['R2_val_best']:.3f} | Val RMSE={summary['RMSE_val_best']:.3f}\n"
        f"Test R²={summary['R2_test_best']:.3f} | Test RMSE={summary['RMSE_test_best']:.3f} | Retrieval Rate={summary['Retrieval_Rate_best']:.3f}\n"
        f"Top Retrieval={summary['top_retrieval']:.3f} | Scaffold Retrieval={summary['scaffold_retrieval']:.3f}"
    )
