import numpy as np
from scipy.stats import norm
from rdkit import DataStructs
from utils.helpers import get_Xy


def acquisition_random(unlabeled_idx, batch_size):
    print(f"Randomly selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
    unlabeled_idx = np.asarray(unlabeled_idx)
    n = len(unlabeled_idx)
    if n == 0:
        return np.array([], dtype=int)

    k = min(batch_size, n)
    
    return np.random.choice(unlabeled_idx, size=k, replace=False)


def acquisition_greedy(y_pred, unlabeled_idx, batch_size):
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
    return [unlabeled_idx[i] for i in np.argsort(y_pred)[:batch_size]]  # lowest residuals = most permeable


def acquisition_ei(mean, std, y_best, unlabeled_idx, batch_size, xi=0.01):
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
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


def acquisition_pi(mean, std, y_best, unlabeled_idx, batch_size, xi=0.01):
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
    std = np.maximum(std, 1e-9)
    imp = y_best - mean - xi
    Z = imp / std
    pi = norm.cdf(Z)
    pi[std < 1e-9] = 0.0

    return [unlabeled_idx[i] for i in np.argsort(-pi)[:batch_size]]


# entropy acquisition. stand-in until proper entropy acquisition is clarified
def acquisition_entropy_gaussian(std, unlabeled_idx, batch_size, eps=1e-12):
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
    std = np.asarray(std)
    std = np.maximum(std, eps)

    # pick largest uncertainty (highest entropy)
    return [unlabeled_idx[i] for i in np.argsort(-std)[:batch_size]]


def acquisition_maxsim_novelty_ecfp(
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size
):
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")
    max_sims = np.zeros(len(fps_unlabeled))

    for i, fp_u in enumerate(fps_unlabeled):
        sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
        max_sims[i] = max(sims)

    # smallest max similarity = most novel
    order = np.argsort(max_sims)

    return [unlabeled_idx[i] for i in order[:batch_size]]


def acquisition_novelty_uncertainty_ecfp(
    std,
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size,
    eps=1e-12
):
    """
    Select points that are both novel and uncertain.

    novelty_i = 1 - max_j Tanimoto(fp_unlabeled_i, fp_labeled_j)
    uncertainty_i = std_i

    score_i = normalized_novelty_i * normalized_uncertainty_i

    Parameters
    ----------
    std : array-like
        GP posterior standard deviation for each unlabeled point.
    fps_labeled : list
        RDKit fingerprints for labeled molecules.
    fps_unlabeled : list
        RDKit fingerprints for unlabeled molecules, aligned with unlabeled_idx.
    unlabeled_idx : array-like
        Indices of unlabeled samples in the original dataset.
    batch_size : int
        Number of samples to acquire.
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    list
        Selected indices from unlabeled_idx.
    """
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")

    std = np.asarray(std, dtype=float)
    unlabeled_idx = np.asarray(unlabeled_idx)

    n = len(unlabeled_idx)
    if n == 0:
        return np.array([], dtype=int)

    if len(fps_unlabeled) != n or len(std) != n:
        raise ValueError("std, fps_unlabeled, and unlabeled_idx must have the same length.")

    # If nothing is labeled yet, fallback to pure uncertainty
    if len(fps_labeled) == 0:
        std_norm = (std - std.min()) / (std.max() - std.min() + eps)
        order = np.argsort(-std_norm)
        k = min(batch_size, n)
        return [unlabeled_idx[i] for i in order[:k]]

    # Compute max similarity to labeled set
    max_sims = np.zeros(n, dtype=float)
    for i, fp_u in enumerate(fps_unlabeled):
        sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
        max_sims[i] = max(sims) if len(sims) > 0 else 0.0

    # Novelty = low similarity -> high novelty
    novelty = 1.0 - max_sims

    # Normalize novelty and uncertainty to [0, 1]
    novelty_norm = (novelty - novelty.min()) / (novelty.max() - novelty.min() + eps)
    std_norm = (std - std.min()) / (std.max() - std.min() + eps)

    # Product combination: high only if both are high
    score = novelty_norm * std_norm

    order = np.argsort(-score)
    k = min(batch_size, n)
    return [unlabeled_idx[i] for i in order[:k]]


def acquisition_novelty_uncertainty_addition(
    std,
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size,
    eps=1e-12,
    weight_novelty=0.5,
):
    """
    Select points that are both novel and uncertain.

    novelty_i = 1 - max_j Tanimoto(fp_unlabeled_i, fp_labeled_j)
    uncertainty_i = std_i

    score_i = weight_novelty * normalized_novelty_i + (1 - weight_novelty) * normalized_uncertainty_i

    Parameters
    ----------
    std : array-like
        GP posterior standard deviation for each unlabeled point.
    fps_labeled : list
        RDKit fingerprints for labeled molecules.
    fps_unlabeled : list
        RDKit fingerprints for unlabeled molecules, aligned with unlabeled_idx.
    unlabeled_idx : array-like
        Indices of unlabeled samples in the original dataset.
    batch_size : int
        Number of samples to acquire.
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    list
        Selected indices from unlabeled_idx.
    """
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")

    std = np.asarray(std, dtype=float)
    unlabeled_idx = np.asarray(unlabeled_idx)

    n = len(unlabeled_idx)
    if n == 0:
        return np.array([], dtype=int)

    if len(fps_unlabeled) != n or len(std) != n:
        raise ValueError("std, fps_unlabeled, and unlabeled_idx must have the same length.")

    # If nothing is labeled yet, fallback to pure uncertainty
    if len(fps_labeled) == 0:
        std_norm = (std - std.min()) / (std.max() - std.min() + eps)
        order = np.argsort(-std_norm)
        k = min(batch_size, n)
        return [unlabeled_idx[i] for i in order[:k]]

    # Compute max similarity to labeled set
    max_sims = np.zeros(n, dtype=float)
    for i, fp_u in enumerate(fps_unlabeled):
        sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
        max_sims[i] = max(sims) if len(sims) > 0 else 0.0

    # Novelty = low similarity -> high novelty
    novelty = 1.0 - max_sims

    # Normalize novelty and uncertainty to [0, 1]
    novelty_norm = (novelty - novelty.min()) / (novelty.max() - novelty.min() + eps)
    std_norm = (std - std.min()) / (std.max() - std.min() + eps)

    score = weight_novelty * novelty_norm + (1 - weight_novelty) * std_norm

    order = np.argsort(-score)
    k = min(batch_size, n)
    return [unlabeled_idx[i] for i in order[:k]]


def acquisition_variance_reduction_gp(
    gp_model,
    X_unlabeled,
    unlabeled_idx,
    batch_size,
    tau2,
    jitter=1e-12,
):
    """
    score(x_j) = sum_i Cov(x_i, x_j)^2 / (Var(x_j) + tau2)
    """
    print(f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples.")

    if len(unlabeled_idx) == 0:
        return []

    _, cov = gp_model.predict(X_unlabeled, return_cov=True)

    scores = []
    for j in range(len(unlabeled_idx)):
        cov_with_xj = cov[:, j]              # [Cov(x_1,x_j), ..., Cov(x_m,x_j)]
        var_xj = cov[j, j]                   # Var(x_j)
        score_xj = np.sum(cov_with_xj ** 2) / (var_xj + tau2 + jitter)
        scores.append(score_xj)

    scores = np.array(scores)
    selected_local = np.argsort(-scores)[:batch_size]
    return [unlabeled_idx[j] for j in selected_local]


def acquisition_novelty_variance_reduction_ecfp(
    gp_model,
    X_unlabeled,
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size,
    tau2,
    prefilter_k,
    jitter=1e-12,
):
    """
    Two-stage acquisition:
      1) Use Tanimoto novelty to keep the top-k most novel unlabeled compounds.
      2) Among those top-k, use GP variance reduction to select the final batch.

    Parameters
    ----------
    gp_model : fitted GaussianProcessRegressor
        GP model already fit on the current labeled set.
    X_unlabeled : np.ndarray, shape (n_unlabeled, d)
        Feature matrix for unlabeled points in the GP/PCA feature space.
    fps_labeled : list
        RDKit fingerprints for currently labeled molecules.
    fps_unlabeled : list
        RDKit fingerprints for unlabeled molecules, aligned with unlabeled_idx.
    unlabeled_idx : array-like
        Original dataset indices corresponding to X_unlabeled / fps_unlabeled.
    batch_size : int
        Number of points to return.
    tau2 : float
        Observation noise variance for variance-reduction denominator.
    prefilter_k : int
        Number of most novel points to keep before variance reduction.
    jitter : float
        Small numerical stabilizer.

    Returns
    -------
    list
        Selected indices from unlabeled_idx.
    """
    print(
        f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples "
        f"using novelty -> variance_reduction with top-k={prefilter_k}."
    )

    unlabeled_idx = np.asarray(unlabeled_idx)
    n = len(unlabeled_idx)

    if n == 0:
        return np.array([], dtype=int)

    if len(fps_unlabeled) != n:
        raise ValueError("fps_unlabeled and unlabeled_idx must have the same length.")
    if X_unlabeled.shape[0] != n:
        raise ValueError("X_unlabeled and unlabeled_idx must have the same number of rows.")
    if prefilter_k is None:
        raise ValueError("prefilter_k must be provided for novelty_variance_reduction.")

    k = min(max(int(prefilter_k), int(batch_size)), n)

    # ----------------------------
    # Stage 1: novelty prefilter
    # ----------------------------
    if len(fps_labeled) == 0:
        # Fallback: if nothing is labeled yet, novelty is undefined/use all
        novelty_local_idx = np.arange(n)
    else:
        max_sims = np.zeros(n, dtype=float)
        for i, fp_u in enumerate(fps_unlabeled):
            sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
            max_sims[i] = max(sims) if len(sims) > 0 else 0.0

        # smallest max similarity = most novel
        novelty_local_idx = np.argsort(max_sims)

    topk_local_idx = novelty_local_idx[:k]

    X_candidates = X_unlabeled[topk_local_idx]
    candidate_global_idx = unlabeled_idx[topk_local_idx]

    # ----------------------------------------
    # Stage 2: variance reduction on top-k
    # ----------------------------------------
    _, cov = gp_model.predict(X_candidates, return_cov=True)

    scores = []
    for j in range(len(candidate_global_idx)):
        cov_with_xj = cov[:, j]
        var_xj = cov[j, j]
        score_xj = np.sum(cov_with_xj ** 2) / (var_xj + tau2 + jitter)
        scores.append(score_xj)

    scores = np.asarray(scores, dtype=float)
    selected_local = np.argsort(-scores)[:min(batch_size, len(candidate_global_idx))]

    return [candidate_global_idx[j] for j in selected_local]


def acquisition_novelty_uncertainty_filter(
    gp_model,
    X_unlabeled,
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size,
    prefilter_k,
):
    """
    Two-stage acquisition:
      1) Use Tanimoto novelty to keep the top-k most novel unlabeled compounds.
      2) Among those top-k, select the compounds with the highest GP predictive uncertainty.

    Parameters
    ----------
    gp_model : fitted GaussianProcessRegressor
        GP model already fit on the current labeled set.
    X_unlabeled : np.ndarray, shape (n_unlabeled, d)
        Feature matrix for unlabeled points in the GP/PCA feature space.
    fps_labeled : list
        RDKit fingerprints for currently labeled molecules.
    fps_unlabeled : list
        RDKit fingerprints for unlabeled molecules, aligned with unlabeled_idx.
    unlabeled_idx : array-like
        Original dataset indices corresponding to X_unlabeled / fps_unlabeled.
    batch_size : int
        Number of points to return.
    prefilter_k : int
        Number of most novel points to keep before uncertainty ranking.

    Returns
    -------
    list
        Selected indices from unlabeled_idx.
    """
    print(
        f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples "
        f"using novelty -> uncertainty with top-k={prefilter_k}."
    )

    unlabeled_idx = np.asarray(unlabeled_idx)
    n = len(unlabeled_idx)

    if n == 0:
        return np.array([], dtype=int)

    if len(fps_unlabeled) != n:
        raise ValueError("fps_unlabeled and unlabeled_idx must have the same length.")
    if X_unlabeled.shape[0] != n:
        raise ValueError("X_unlabeled and unlabeled_idx must have the same number of rows.")
    if prefilter_k is None:
        raise ValueError("prefilter_k must be provided for novelty_uncertainty.")

    k = min(max(int(prefilter_k), int(batch_size)), n)

    # ----------------------------
    # Stage 1: novelty prefilter
    # ----------------------------
    if len(fps_labeled) == 0:
        # Fallback: if nothing is labeled yet, use all
        novelty_local_idx = np.arange(n)
    else:
        max_sims = np.zeros(n, dtype=float)
        for i, fp_u in enumerate(fps_unlabeled):
            sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
            max_sims[i] = max(sims) if len(sims) > 0 else 0.0

        # smallest max similarity = most novel
        novelty_local_idx = np.argsort(max_sims)

    topk_local_idx = novelty_local_idx[:k]

    X_candidates = X_unlabeled[topk_local_idx]
    candidate_global_idx = unlabeled_idx[topk_local_idx]

    # ----------------------------------------
    # Stage 2: uncertainty on top-k
    # ----------------------------------------
    _, std = gp_model.predict(X_candidates, return_std=True)

    # highest uncertainty first
    selected_local = np.argsort(-std)[:min(batch_size, len(candidate_global_idx))]

    return [candidate_global_idx[j] for j in selected_local]


def acquisition_variance_reduction_novelty_ecfp(
    gp_model,
    X_unlabeled,
    fps_labeled,
    fps_unlabeled,
    unlabeled_idx,
    batch_size,
    tau2,
    prefilter_k,
    jitter=1e-12,
):
    """
    Two-stage acquisition:
      1) Use GP variance reduction to keep the top-k unlabeled compounds.
      2) Among those top-k, use Tanimoto novelty to select the final batch.

    Parameters
    ----------
    gp_model : fitted GaussianProcessRegressor
        GP model already fit on the current labeled set.
    X_unlabeled : np.ndarray, shape (n_unlabeled, d)
        Feature matrix for unlabeled points in the GP/PCA feature space.
    fps_labeled : list
        RDKit fingerprints for currently labeled molecules.
    fps_unlabeled : list
        RDKit fingerprints for unlabeled molecules, aligned with unlabeled_idx.
    unlabeled_idx : array-like
        Original dataset indices corresponding to X_unlabeled / fps_unlabeled.
    batch_size : int
        Number of points to return.
    tau2 : float
        Observation noise variance for variance-reduction denominator.
    prefilter_k : int
        Number of highest variance-reduction points to keep before novelty filtering.
    jitter : float
        Small numerical stabilizer.

    Returns
    -------
    list
        Selected indices from unlabeled_idx.
    """
    print(
        f"selecting {batch_size} samples from {len(unlabeled_idx)} unlabeled samples "
        f"using variance_reduction -> novelty with top-k={prefilter_k}."
    )

    unlabeled_idx = np.asarray(unlabeled_idx)
    n = len(unlabeled_idx)

    if n == 0:
        return np.array([], dtype=int)

    if len(fps_unlabeled) != n:
        raise ValueError("fps_unlabeled and unlabeled_idx must have the same length.")
    if X_unlabeled.shape[0] != n:
        raise ValueError("X_unlabeled and unlabeled_idx must have the same number of rows.")
    if prefilter_k is None:
        raise ValueError("prefilter_k must be provided for variance_reduction_novelty.")

    k = min(max(int(prefilter_k), int(batch_size)), n)

    # ----------------------------------------
    # Stage 1: variance reduction prefilter
    # ----------------------------------------
    _, cov = gp_model.predict(X_unlabeled, return_cov=True)

    vr_scores = np.zeros(n, dtype=float)
    for j in range(n):
        cov_with_xj = cov[:, j]
        var_xj = cov[j, j]
        vr_scores[j] = np.sum(cov_with_xj ** 2) / (var_xj + tau2 + jitter)

    # largest variance reduction scores = best
    vr_order = np.argsort(-vr_scores)
    topk_local_idx = vr_order[:k]

    fps_candidates = [fps_unlabeled[i] for i in topk_local_idx]
    candidate_global_idx = unlabeled_idx[topk_local_idx]

    # ----------------------------
    # Stage 2: novelty on top-k
    # ----------------------------
    if len(fps_labeled) == 0:
        # If nothing is labeled yet, novelty vs labeled set is undefined.
        # Fall back to first batch_size among top-k VR points.
        return [candidate_global_idx[i] for i in range(min(batch_size, len(candidate_global_idx)))]

    max_sims = np.zeros(len(fps_candidates), dtype=float)
    for i, fp_u in enumerate(fps_candidates):
        sims = DataStructs.BulkTanimotoSimilarity(fp_u, fps_labeled)
        max_sims[i] = max(sims) if len(sims) > 0 else 0.0

    # smallest max similarity = most novel
    novelty_order = np.argsort(max_sims)
    selected_local = novelty_order[:min(batch_size, len(candidate_global_idx))]

    return [candidate_global_idx[i] for i in selected_local]
