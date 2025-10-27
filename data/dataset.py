import numpy as np
from sklearn.model_selection import train_test_split


class Dataset:
    def __init__(self, data, X_col="ecfp", y_col="MTB Standardized Residuals"):
        self.X_col = X_col
        self.y_col = y_col
        self.data = data.dropna(subset=[self.X_col]).reset_index(drop=True)

    def get_X(self) -> np.ndarray:
        return np.stack(self.data[self.X_col].values)

    def get_y(self) -> np.ndarray:
        return self.data[self.y_col].values

    def set_y(self, y: np.ndarray):
        y = np.asarray(y, dtype=float)
        if len(y) != len(self.data):
            raise ValueError(f"set_y length mismatch: got {len(y)} vs {len(self.data)}")
        # Ensure the column exists and assign
        if self.y_col not in self.data.columns:
            self.data[self.y_col] = np.nan
        self.data.loc[:, self.y_col] = y

    def labeled_mask(self) -> np.ndarray:
        y = self.get_y()
        return ~np.isnan(y)

    def unlabeled_mask(self) -> np.ndarray:
        return ~self.labeled_mask()

    def update_label(self, idx: int, y_value: float):
        self.data.loc[idx, self.y_col] = y_value


class RevealOracle:
    """
    Holds the full ground-truth labels (y_true) and reveals them on request.
    """
    def __init__(self, y_true: np.ndarray):
        self.y_true = np.asarray(y_true, dtype=float)

    def query_by_index(self, idx: int) -> float:
        return float(self.y_true[idx])


def get_al_dataset(data, X_col, y_col, initial_size=500):
    # 0) Work only with rows that have ECFP (Dataset drops these anyway)
    data = data[[X_col, y_col]]
    valid_mask = data[X_col].notna().values
    data_valid = data.loc[valid_mask].reset_index(drop=True)

    # 1) Add an orig_index column for traceability (optional but useful)
    data_valid["orig_index"] = np.arange(len(data_valid))

    # 2) Build arrays from valid data
    X_all = np.stack(data_valid[X_col].values)
    y_true_full_all = np.asarray(data_valid[y_col].values)

    # 3) Split indices (pool vs test) with NO leakage
    all_idx = np.arange(len(data_valid))
    pool_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)

    # 4) Pool dataset (what AL will mutate via NaNs)
    data_pool = data_valid.iloc[pool_idx].reset_index(drop=True)
    dataset_pool = Dataset(data_pool, X_col, y_col)  # safe: all rows have ecfp

    # 5) Oracle aligned to pool order only
    y_true_full_pool = y_true_full_all[pool_idx]
    oracle = RevealOracle(y_true_full_pool)

    # 6) Held-out test arrays (never enter the AL dataset)
    X_test = X_all[test_idx]
    y_test = y_true_full_all[test_idx]

    # 7) Choose initial labeled indices *in pool index space*
    rng = np.random.RandomState(0)
    initial_idx_pool = rng.choice(len(dataset_pool.data), size=initial_size, replace=False)

    return dataset_pool, initial_idx_pool, y_true_full_pool, oracle, X_test, y_test
