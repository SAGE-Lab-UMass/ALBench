import numpy as np
from scipy.stats import norm


def expected_improvement_minimization(mu, sigma, mu_best, xi=0.01):
    sigma = np.maximum(sigma, 1e-9)
    imp = mu_best - mu - xi
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-9] = 0.0
    ei = np.maximum(ei, 0.0)
    return ei


class AcquisitionFunction:
    """
    Acquisition functions take mean and std as input
    and return a score per point (N,).
    """
    def __init__(self, func):
        """
        func: callable
            Signature: func(mu: np.ndarray, std: np.ndarray) -> np.ndarray
            where mu.shape = std.shape = (N,)
        """
        self.func = func

    def __call__(self, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        if mu.shape != std.shape:
            raise ValueError(f"mu and std must have the same shape, got {mu.shape} vs {std.shape}")
        scores = self.func(mu, std)
        if scores.shape != mu.shape:
            raise ValueError("Acquisition function must return shape (N,)")
        return scores


def make_pi(dataset, minimize=True):
    def _pi(mu, std):
        y = dataset.get_y()
        mask = ~np.isnan(y)
        y_best = np.nanmin(y[mask]) if minimize else np.nanmax(y[mask])
        imp = (y_best - mu) if minimize else (mu - y_best)
        Z = imp / (std + 1e-9)
        return norm.cdf(Z)
    return _pi


def make_ei(dataset, *, minimize=True, xi=0.0, eps=1e-9):
    """
    EI with dynamic y_best from the current labeled pool.
    xi: exploration parameter (>=0). Larger -> more exploration.
    """
    def _ei(mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        y = dataset.get_y()
        mask = ~np.isnan(y)
        if not np.any(mask):
            raise ValueError("No labeled points to compute y_best.")
        y_best = np.nanmin(y[mask]) if minimize else np.nanmax(y[mask])

        std = np.maximum(std, 1e-12)  # numerical safety
        # improvement term
        imp = (y_best - mu - xi) if minimize else (mu - y_best - xi)
        Z = imp / (std + eps)
        return imp * norm.cdf(Z) + std * norm.pdf(Z)
    return _ei


def make_ucb(dataset, *, minimize=True, kappa=2.0):
    """
    UCB (Upper Confidence Bound) acquisition function with dynamic exploration.

    kappa: exploration parameter (>0).
           - Larger kappa = more exploration (weights uncertainty more)
           - Smaller kappa = more exploitation (weights mean more)
    """
    def _ucb(mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        # UCB for minimization or maximization
        if minimize:
            # For minimization, we want low mean and low uncertainty
            # Equivalent to "Lower Confidence Bound" (LCB)
            return mu - kappa * std
        else:
            # For maximization, we want high mean and high uncertainty
            return mu + kappa * std
    return _ucb


def make_random(seed=None):
    rng = np.random.RandomState(seed)

    def _random(mu, std):
        return rng.rand(len(mu))
    return _random


def get_acquisition_function(name: str, dataset, **kwargs) -> AcquisitionFunction:
    name = name.lower()
    if name == "pi":
        func = make_pi(dataset, **kwargs)
    elif name == "ei":
        func = make_ei(dataset, **kwargs)
    elif name == "ucb":
        func = make_ucb(dataset, **kwargs)
    elif name == "random":
        func = make_random(**kwargs)
    else:
        raise ValueError(f"Unknown acquisition function: {name}")
    return AcquisitionFunction(func)
