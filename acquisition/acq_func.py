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
