import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, root_mean_squared_error

from acquisition.acq_func import expected_improvement_minimization


# Gaussian Process training
def train_gaussian_process(X_train, X_val, y_train, y_val, n_components=50, subset_size=2000, random_state=42):
    if len(X_train) > subset_size:
        idx = np.random.choice(len(X_train), subset_size, replace=False)
        X_train_sub = X_train[idx]
        y_train_sub = y_train[idx]
    else:
        X_train_sub, y_train_sub = X_train, y_train

    pca = PCA(n_components=min(n_components, X_train_sub.shape[1]), random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_sub)
    X_val_pca = pca.transform(X_val)

    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=random_state, alpha=1e-3)
    gp.fit(X_train_pca, y_train_sub)

    y_val_pred = gp.predict(X_val_pca)
    return gp, pca, y_val_pred


def select_diverse_initial(X, n_samples, seed):
    if n_samples >= X.shape[0]:
        return np.arange(X.shape[0])
    kmeans = KMeans(n_clusters=n_samples, random_state=seed, n_init=10).fit(X)
    init_idx = []
    for c in range(n_samples):
        center = kmeans.cluster_centers_[c]
        dist = np.linalg.norm(X - center, axis=1)
        idx = int(np.argmin(dist))
        init_idx.append(idx)
    return np.array(init_idx, dtype=int)


def retrieval_rate(gp_model, X_test, y_test,
                   strategy, n_select, k_top,
                   mu_best=None, xi=0.01):
    """
    Compute retrieval rate on the test set:
        - Top-K is determined by sorting y_test from high to low
        - Select n_select samples from test set using the current model + acquisition function
        - Return the proportion of hits in Top-K
    """
    # Top-K X_test
    K = min(k_top, len(y_test))
    # topk_idx = np.argsort(y_test)[::-1][:K]  # Descending order
    topk_idx = np.argsort(y_test)[:K]  # Ascending order
    topk_set = set(topk_idx.tolist())

    if strategy == 'EI':
        mu, sigma = gp_model.predict(X_test, return_std=True)
        ei_vals = expected_improvement_minimization(mu, sigma, mu_best, xi=xi)
        order = np.argsort(-ei_vals)
    elif strategy == 'random':
        order = np.random.permutation(len(y_test))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    n = min(n_select, len(order))
    chosen = order[:n]
    hit = sum((int(i) in topk_set) for i in chosen)

    return float(hit) / float(n) if n > 0 else 0.0


def run_gp_active_learning(X_pool, y_pool, X_val, y_val,
                           X_test, y_test, seed, strategy='EI',
                           n_initial=200, n_iterations=15, n_batch=50):
    init_idx = select_diverse_initial(X_pool, n_initial, seed)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    history = []

    for it in range(n_iterations):
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            subset_size=1000,
            random_state=seed + it
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = gp_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = gp_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        mu_best = np.min(y_train_al) if strategy == 'EI' else None
        retrieval_rate_test = retrieval_rate(
            gp_model=gp_model,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            mu_best=mu_best,
            xi=0.01,
        )

        history.append({
            "round": it + 1,
            "n_labeled": len(labeled_idx),
            "RMSE_val": rmse_val,
            "R2_val": r2_val,
            "RMSE_test": rmse_test,
            "R2_test": r2_test,
            "retrieval_rate": retrieval_rate_test,
        })

        # Select the next batch
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mu, sigma = gp_model.predict(X_unl_pca, return_std=True)

        # Extend acquisition functions here
        if strategy == 'EI':
            ei_vals = expected_improvement_minimization(mu, sigma, mu_best, xi=0.01)
            order_rel = np.argsort(-ei_vals)
        elif strategy == 'random':
            order_rel = np.random.permutation(len(unlabeled_idx))

        pick_rel = order_rel[:min(n_batch, len(order_rel))]
        new_idx = [unlabeled_idx[i] for i in pick_rel]
        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history
