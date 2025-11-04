import numpy as np
import os
import random
import torch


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


def get_Xy(sample_list):
    X = np.stack([s["repr"] for s in sample_list], axis=0)
    y = np.array([s["y"] for s in sample_list], dtype=float)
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

    summary = {
        # val
        "RMSE_val_best": float(val_rmse.min()),
        "R2_val_best": float(val_r2.max()),
        # test
        "RMSE_test_best": float(test_rmse.min()),
        "R2_test_best": float(test_r2.max()),
    }

    print(
        f"Val R²={summary['R2_val_best']:.3f} | Val RMSE={summary['RMSE_val_best']:.3f}\n"
        f"Test R²={summary['R2_test_best']:.3f} | Test RMSE={summary['RMSE_test_best']:.3f}"
    )
