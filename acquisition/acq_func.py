import numpy as np
from scipy.stats import norm
from rdkit import DataStructs


def acquisition_random(unlabeled_idx, batch_size):
    return np.random.choice(unlabeled_idx, size=batch_size, replace=False)


def acquisition_greedy(y_pred, unlabeled_idx, batch_size):
    return [unlabeled_idx[i] for i in np.argsort(y_pred)[:batch_size]]  # lowest residuals = most permeable


def acquisition_ucb(mean, std, unlabeled_idx, batch_size, beta=2.0):
    ucb = mean - beta * std  # minimize residuals, add uncertainty
    return [unlabeled_idx[i] for i in np.argsort(ucb)[:batch_size]]


def acquisition_ei(mean, std, y_best, unlabeled_idx, batch_size, xi=0.01):
    std = np.maximum(std, 1e-9)
    imp = y_best - mean - xi
    Z = imp / std
    ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
    ei[std < 1e-9] = 0.0
    ei = np.maximum(ei, 0.0)

    # descending order
    return [unlabeled_idx[i] for i in np.argsort(-ei)[:batch_size]]


# New acquisition functions: (1. Entropy sampling; 2. Purely exploratory from UCB; 3. Balance of UCB)


def acquisition_ucb(mean, std, unlabeled_idx, batch_size, beta=2.0):
    """
    Standard UCB-style acquisition (for minimizing mean).
    Balances exploitation (mean) and exploration (std).
    """
    std = np.maximum(std, 1e-9)
    ucb = mean - beta * std
    return [unlabeled_idx[i] for i in np.argsort(ucb)[:batch_size]]


def acquisition_ucb_explore(std, unlabeled_idx, batch_size):
    """
    Greedy exploratory acquisition (pure exploration):
    picks highest uncertainty points.
    """
    std = np.maximum(std, 1e-9)
    return [unlabeled_idx[i] for i in np.argsort(-std)[:batch_size]]

def acquisition_entropy(std, unlabeled_idx, batch_size):
    """
    Entropy sampling for Gaussian predictions:
        H = 0.5 * log(2πeσ²)

    For Gaussian models, entropy ranking is monotonic in std (same ordering).
    """
    std = np.maximum(std, 1e-9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * std**2)
    return [unlabeled_idx[i] for i in np.argsort(-entropy)[:batch_size]]



def acquisition_bald(std_total, unlabeled_idx, batch_size, noise_var, eps=1e-12):
    """
    BALD for GP regression (mutual information between y and model parameters).

    Requires decomposing predictive variance into:
      var_y(x) = var_f(x) + noise_var

    Inputs:
      std_total: predictive std of y (e.g., from gp.predict(..., return_std=True))
      noise_var: observation noise variance σ_n^2 (scalar or array-like)

    BALD score:
      I[y, f] = 0.5 * log(1 + var_f / noise_var)

    Notes:
      - If you pass noise_var too large/small, BALD will be distorted.
      - If your model doesn't have an explicit noise term, pick a small constant.
    """
    std_total = np.asarray(std_total)
    var_y = np.maximum(std_total**2, eps)

    # allow scalar or vector noise variance
    noise_var = np.asarray(noise_var)
    if noise_var.ndim == 0:
        noise_var_u = noise_var
    else:
        noise_var_u = noise_var

    # latent/function variance (epistemic component)
    var_f = np.maximum(var_y - noise_var_u, eps)

    bald = 0.5 * np.log(1.0 + (var_f / (noise_var_u + eps)))

    # pick highest BALD
    return [unlabeled_idx[i] for i in np.argsort(-bald)[:batch_size]]

def acquisition_maxsim_novelty_ecfp(
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size
):

    max_sims = np.zeros(len(fps_unlabeled))

    for i, fp_u in enumerate(fps_unlabeled):
        sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
        max_sims[i] = max(sims)

    # smallest max similarity = most novel
    order = np.argsort(max_sims)

    return [unlabeled_idx[i] for i in order[:batch_size]]
