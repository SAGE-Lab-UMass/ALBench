import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error

from data_tools.dataset import get_scaffold
from model.GNN_pipeline import run_GNN_on_round
from acquisition.acq_func import (acquisition_random,
                                  acquisition_greedy,
                                  acquisition_ucb,
                                  acquisition_ei,
                                  acquisition_entropy,
                                  acquisition_maxsim_novelty_ecfp,
                                  acquisition_bald)


# Surrogate model training
def train_surrogate_model(X_train, X_val, y_train, y_val,
                          model_type, n_components=50,
                          subset_size=None, random_state=42):
    subset_size = len(X_train) if subset_size is None else subset_size
    if len(X_train) > subset_size:
        idx = np.random.choice(len(X_train), subset_size, replace=False)
        X_train_sub = X_train[idx]
        y_train_sub = y_train[idx]
    else:
        X_train_sub, y_train_sub = X_train, y_train

    pca = PCA(n_components=min(n_components, X_train_sub.shape[1]), random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_sub)
    X_val_pca = pca.transform(X_val)

    if model_type == "gp":
        kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0)
        sg_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=random_state, alpha=1e-3)
    elif model_type == "rf":
        sg_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )
    sg_model.fit(X_train_pca, y_train_sub)

    y_val_pred = sg_model.predict(X_val_pca)
    return sg_model, pca, y_val_pred


def rf_predict_mean_std(rf_model, X):
    """
    Approximate predictive mean and std from a RandomForestRegressor
    using the per-tree predictions.
    """
    # shape: (n_trees, n_samples)
    all_tree_preds = np.stack(
        [estimator.predict(X) for estimator in rf_model.estimators_],
        axis=0
    )
    mean = np.mean(all_tree_preds, axis=0)
    std = np.std(all_tree_preds, axis=0)
    return mean, std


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


def retrieval_rate(sg_model, model_type, X_test, y_test,
                   strategy, n_select, k_top,
                   y_best=None, beta=2.0, xi=0.01):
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

    unlabeled_idx = np.arange(len(y_test))
    if model_type == "gp":
        mean, std = sg_model.predict(X_test, return_std=True)
    elif model_type == "rf":
        mean, std = rf_predict_mean_std(sg_model, X_test)

    if strategy == 'random':
        new_idx = acquisition_random(unlabeled_idx, n_select)
    elif strategy == 'greedy':
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)
    elif strategy == 'UCB':
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)
    elif strategy == 'EI':
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    elif strategy == 'entropy':
        new_idx = acquisition_entropy(std, unlabeled_idx, n_select)
    # elif strategy == 'tanimoto':
    #     if X_pool_ecfp is None:
    #         raise ValueError("novelty acquisition requires X_pool_ecfp (list of RDKit BitVects).")
    #     if labeled_idx is None:
    #         raise ValueError("novelty acquisition requires labeled_idx.")

    #     fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
    #     fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

    #     new_idx = acquisition_maxsim_novelty_ecfp(
    #         fps_labeled,
    #         fps_unlabeled,
    #         unlabeled_idx,
    #         n_select
    #     )

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0


def run_active_learning(X_pool, y_pool, X_val, y_val, X_test, y_test,
                           smiles_pool, model_type, seed, strategy='EI',
                           n_initial=200, n_iterations=15, n_batch=50):
    np.random.seed(seed)
    init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    print("Data representation shape:", X_pool.shape)

    # top_retrieval, scaffold_retrieval
    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        sg_model, pca_model, _ = train_surrogate_model(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            model_type=model_type,
            n_components=min(50, X_train_al.shape[1]),
            # subset_size=1000,
            random_state=seed + it
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = sg_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = sg_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if strategy == 'EI' else None
        retrieval_rate_test = retrieval_rate(
            sg_model=sg_model,
            model_type=model_type,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            y_best=y_best,
            beta=2.0,
            xi=0.01,
        )

        # top_retrieval and scaffold_retrieval percentage rate during AL
        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (
            n_scaffolds_labeled / float(n_scaffolds_total)
            if n_scaffolds_total > 0 else 0.0
        )

        history.append({
            "round": it + 1,
            "n_labeled": len(labeled_idx),
            "RMSE_val": rmse_val,
            "R2_val": r2_val,
            "RMSE_test": rmse_test,
            "R2_test": r2_test,
            "retrieval_rate_test": retrieval_rate_test,
            "top_retrieval": top_retrieval,
            "scaffold_retrieval": scaffold_retrieval,
        })

        # Select the next batch
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        if model_type == "gp":
            mean, std = sg_model.predict(X_unl_pca, return_std=True)
        elif model_type == "rf":
            mean, std = rf_predict_mean_std(sg_model, X_unl_pca)

        # Extend acquisition functions here
        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_GNN_active_learning(train_list, val_list, test_list, smiles_pool, model_type,
                               save_dir, GNN="Chemprop", epochs=50, batch_size=50,
                               sec_repr=None, seed=42, strategy='EI',
                               n_initial=200, n_iterations=15, n_batch=50):
    np.random.seed(seed)
    init_idx = np.random.choice(len(train_list), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

    # top_retrieval, scaffold_retrieval
    y_pool = np.array([data.y.item() for data in train_list])
    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):
        # Only use the train_list[labeled_idx] part to train GNN
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
            train_list, val_list, test_list,
            labeled_idx, save_dir,
            GNN, epochs, batch_size,
            seed, sec_repr=sec_repr
        )

        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        print("Data representation shape:", X_train_al.shape, flush=True)

        sg_model, pca_model, _ = train_surrogate_model(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            model_type=model_type,
            n_components=min(50, X_train_al.shape[1]),
            # subset_size=1000,
            random_state=seed + it
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = sg_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = sg_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if strategy == 'EI' else None
        retrieval_rate_test = retrieval_rate(
            sg_model=sg_model,
            model_type=model_type,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            y_best=y_best,
            beta=2.0,
            xi=0.01,
        )

        # top_retrieval and scaffold_retrieval percentage rate during AL
        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (
            n_scaffolds_labeled / float(n_scaffolds_total)
            if n_scaffolds_total > 0 else 0.0
        )

        history.append({
            "round": it + 1,
            "n_labeled": len(labeled_idx),
            "RMSE_val": rmse_val,
            "R2_val": r2_val,
            "RMSE_test": rmse_test,
            "R2_test": r2_test,
            "retrieval_rate_test": retrieval_rate_test,
            "top_retrieval": top_retrieval,
            "scaffold_retrieval": scaffold_retrieval,
        })

        # Select the next batch
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        if model_type == "gp":
            mean, std = sg_model.predict(X_unl_pca, return_std=True)
        elif model_type == "rf":
            mean, std = rf_predict_mean_std(sg_model, X_unl_pca)

        # Extend acquisition functions here
        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_surrogate_once(X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                model_type, seed,
                ):
    """
    Baseline: No AL, only use the train set to train a GP
    """
    sg_model, pca_model, _ = train_surrogate_model(
        X_train=X_train, X_val=X_val,
        y_train=y_train, y_val=y_val,
        model_type=model_type,
        n_components=min(50, X_train.shape[1]),
        random_state=seed,
    )

    X_val_pca = pca_model.transform(X_val)
    y_val_pred = sg_model.predict(X_val_pca)
    rmse_val = root_mean_squared_error(y_val, y_val_pred)
    r2_val = r2_score(y_val, y_val_pred)

    X_test_pca = pca_model.transform(X_test)
    y_test_pred = sg_model.predict(X_test_pca)
    rmse_test = root_mean_squared_error(y_test, y_test_pred)
    r2_test = r2_score(y_test, y_test_pred)

    history = [
        {
            "round": 1,
            "n_labeled": int(len(X_train)),
            "RMSE_val": float(rmse_val),
            "R2_val": float(r2_val),
            "RMSE_test": float(rmse_test),
            "R2_test": float(r2_test),
        }
    ]
    return history
