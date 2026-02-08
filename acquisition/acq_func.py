import numpy as np
from scipy.stats import norm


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


def acquisition_pi(mean, std, y_best, unlabeled_idx, batch_size, xi=0.01):
    std = np.maximum(std, 1e-9)
    imp = y_best - mean - xi
    Z = imp / std
    pi = norm.cdf(Z)
    pi[std < 1e-9] = 0.0

    return [unlabeled_idx[i] for i in np.argsort(-pi)[:batch_size]]