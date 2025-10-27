import numpy as np
from typing import Sequence, Optional, Tuple
from dataclasses import dataclass, field
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor

from acquisition.acq_func import AcquisitionFunction
from data.dataset import Dataset, RevealOracle


class Model:
    def __init__(self, model):
        self.model = model  # e.g., sklearn regressor

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def clone(self):
        return Model(clone(self.model))


@dataclass
class ActiveLearningPipeline:
    data: Dataset
    base_model: Model
    n_models: int
    acquisition: AcquisitionFunction
    oracle: RevealOracle
    batch_size: int = 1
    random_state: Optional[int] = 42

    X_test: np.ndarray = field(default=None)
    y_test: np.ndarray = field(default=None)

    # internals that should not be passed in constructor
    _round: int = field(default=0, init=False)
    _committee: Optional[Sequence["Model"]] = field(default=None, init=False)
    _pred_matrix: Optional[np.ndarray] = field(default=None, init=False)  # shape (n_models, N)

    def initialize_with_labeled_indices(self, labeled_indices: Sequence[int], y_true_full: np.ndarray):
        """
        Start with a subset labeled; others remain NaN.
        """
        N = len(self.data.get_y())
        if len(y_true_full) != N:
            raise ValueError("y_true_full length must match dataset length.")
        y = np.full(N, np.nan, dtype=float)
        y[np.array(labeled_indices, dtype=int)] = np.asarray(y_true_full, dtype=float)[labeled_indices]
        self.data.set_y(y)

    def get_labeled_arrays(self):
        """Return (X_lab, y_lab) for currently labeled data."""
        X = self.data.get_X()
        y = self.data.get_y()
        mask = ~np.isnan(y)
        return X[mask], y[mask]

    def evaluate(self) -> dict:
        """
        Fit a fresh copy of base_model on current labeled set, evaluate on test set.
        Returns a dict of metrics.
        """
        X_lab, y_lab = self.get_labeled_arrays()
        if len(y_lab) == 0:
            raise ValueError("No labeled data to train evaluation model.")

        X_test, y_test = self.X_test, self.y_test

        # clone base model to avoid messing with committee internals
        est = clone(self.base_model.model)
        est.fit(X_lab, y_lab)
        y_pred = est.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        return {
            "n_labeled": len(y_lab),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }

    def _fit_committee(self):
        X = self.data.get_X()
        y = self.data.get_y()
        labeled_mask = ~np.isnan(y)
        if labeled_mask.sum() == 0:
            raise ValueError("No labeled data to fit.")

        X_lab, y_lab = X[labeled_mask], y[labeled_mask]
        N_lab = len(X_lab)

        rng = np.random.RandomState(None if self.random_state is None else self.random_state + 7919 * (self._round + 1))

        committee = []
        preds = []
        for m in range(self.n_models):
            est = self.base_model.clone().model
            if hasattr(est, "get_params") and "random_state" in est.get_params():
                est.set_params(random_state=(None if self.random_state is None else self.random_state + 37 * (self._round + 1) + m))

            # bootstrap (with replacement) same size as labeled set
            boot_idx = rng.randint(0, N_lab, size=N_lab)
            X_boot, y_boot = X_lab[boot_idx], y_lab[boot_idx]
            est.fit(X_boot, y_boot)

            wrapped = Model(est)
            committee.append(wrapped)
            preds.append(wrapped.predict(X))  # predict on ALL N points

        self._committee = committee
        self._pred_matrix = np.vstack(preds)  # (n_models, N)

    def _select_batch_indices(self, scores: np.ndarray) -> np.ndarray:
        y = self.data.get_y()
        unlabeled_idx = np.where(np.isnan(y))[0]
        if unlabeled_idx.size == 0:
            return np.array([], dtype=int)
        # pick top-k among unlabeled by score
        s = scores[unlabeled_idx]
        order = np.argsort(s)[::-1]  # higher score = more uncertain
        return unlabeled_idx[order[: self.batch_size]]

    def _reveal_and_update(self, chosen_idx: np.ndarray):
        for idx in chosen_idx:
            y_new = self.oracle.query_by_index(int(idx))
            self.data.update_label(int(idx), float(y_new))

    def run_round(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        1) fit committee on current labeled data
        2) score all points via acquisition(pred_matrix)
        3) pick top-k unlabeled
        4) reveal labels via oracle and update
        Returns: (chosen_indices, scores)
        """
        X = self.data.get_X()
        y = self.data.get_y()
        labeled_mask = ~np.isnan(y)
        if labeled_mask.sum() == 0:
            raise ValueError("No labeled data to fit.")

        # --- sklearn GP path ---
        if isinstance(self.base_model.model, GaussianProcessRegressor):
            print("GP working")
            est = clone(self.base_model.model)

            if hasattr(est, "get_params") and "random_state" in est.get_params():
                rs = None if self.random_state is None else self.random_state + 37 * (self._round + 1)
                est.set_params(random_state=rs)

            est.fit(X[labeled_mask], y[labeled_mask])

            # sklearn GP supports return_std
            mu, std = est.predict(X, return_std=True)
            self._pred_matrix = np.vstack([mu, std])

            scores = self.acquisition(mu, std)

        else:
            # --- default committee path (RFs etc.) ---
            self._fit_committee()                         # builds self._pred_matrix: (n_models, N)
            preds = self._pred_matrix
            if preds.shape[0] < 2:
                mu = preds[0]
                std = np.zeros_like(mu)
            else:
                mu = np.mean(preds, axis=0)
                std = np.std(preds, axis=0, ddof=1)
            std = np.maximum(std, 1e-12)

        scores = self.acquisition(mu, std)
        if scores.shape[0] != X.shape[0]:
            raise ValueError("Acquisition must return shape (N,)")

        chosen = self._select_batch_indices(scores)
        self._reveal_and_update(chosen)
        self._round += 1
        return chosen, scores.copy()


def run_pipeline(pipeline, initial_idx, y_true_full):
    pipeline.initialize_with_labeled_indices(initial_idx, y_true_full)

    history = []
    for r in range(20):
        chosen, _ = pipeline.run_round()  # one AL iteration
        metrics = pipeline.evaluate()  # evaluate on held-out test set
        history.append(metrics)
        print(f"Round {r+1}: n={metrics['n_labeled']}, "
              f"RMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, R2={metrics['R2']:.3f}")
    return history
