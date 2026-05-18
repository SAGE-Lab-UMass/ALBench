import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, root_mean_squared_error

from data_tools.dataset import get_scaffold
from model.GNN_pipeline_exp_A import run_GNN_on_round
from acquisition.acq_func import (
    acquisition_random,
    acquisition_greedy,
    acquisition_ucb,
    acquisition_ei,
    acquisition_pi,
)

# experiment A new import
from utils.GNN_utils import FeatureScaler, TargetScaler


# NOTE:
# this script implements "Experiment A" by scaling train/val/test ONCE outside
# the AL loop, then calling run_GNN_on_round(...) with pre-scaled lists.
#
# To avoid double-scaling, run_GNN_on_round must be updated (it is updated in GNN_pipeline_exp_A.py)
# so that there is an option to skip the per-round scaler fitting and just use the provided scalers.
#
# i.e. run_GNN_on_round(..., tgt_scaler=None, skip_scaling=False)
#
# also, run_GNN_on_round has the per-round scaler fitting with:
#   if not skip_scaling:  # do existing fit_transform logic
#   else:                # do NOT scale; just train/extract using the provided lists


# Gaussian Process training
def train_gaussian_process(X_train, X_val, y_train, y_val, n_components=50, subset_size=None, random_state=42):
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


def retrieval_rate(
    gp_model,
    X_test,
    y_test,
    strategy,
    n_select,
    k_top,
    y_best=None,
    beta=2.0,
    xi=0.01,
):
    """
    Compute retrieval rate on the test set:
        - Top-K is determined by sorting y_test from low to high (since you're minimizing)
        - Select n_select samples from test set using the current model + acquisition function
        - Return the proportion of hits in Top-K
    """
    # Top-K X_test
    K = min(k_top, len(y_test))
    # topk_idx = np.argsort(y_test)[::-1][:K]  # Descending order
    topk_idx = np.argsort(y_test)[:K]  # Ascending order
    topk_set = set(topk_idx.tolist())

    unlabeled_idx = np.arange(len(y_test))
    mean, std = gp_model.predict(X_test, return_std=True)

    if strategy == "random":
        new_idx = acquisition_random(unlabeled_idx, n_select)
    elif strategy == "greedy":
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)
    elif strategy == "UCB":
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)
    elif strategy == "EI":
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    elif strategy == "PI":
        new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0



# Experiment A helper — scale splits ONCE outside the loop
def scale_splits_once(train_list, val_list, test_list):
    """
    Fit FeatureScaler + TargetScaler ONCE on the FULL train_list,
    then transform train/val/test.

    Returns:
      train_list_s, val_list_s, test_list_s, feat_scaler, tgt_scaler
    """
    feat_scaler = FeatureScaler(targets=["x", "edge_attr"])
    train_list_s = feat_scaler.fit_transform(train_list)
    val_list_s = feat_scaler.transform(val_list)
    test_list_s = feat_scaler.transform(test_list)

    tgt_scaler = TargetScaler()
    train_list_s = tgt_scaler.fit_transform(train_list_s)
    val_list_s = tgt_scaler.transform(val_list_s)
    test_list_s = tgt_scaler.transform(test_list_s)

    return train_list_s, val_list_s, test_list_s, feat_scaler, tgt_scaler



def run_gp_active_learning(
    X_pool,
    y_pool,
    X_val,
    y_val,
    X_test,
    y_test,
    smiles_pool,
    seed,
    strategy="EI",
    n_initial=200,
    n_iterations=15,
    n_batch=50,
):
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

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            # subset_size=1000,
            random_state=seed + it,
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = gp_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = gp_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if (strategy == "EI" or strategy == "PI") else None
        retrieval_rate_test = retrieval_rate(
            gp_model=gp_model,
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
        scaffold_retrieval = (n_scaffolds_labeled / float(n_scaffolds_total)) if n_scaffolds_total > 0 else 0.0

        history.append(
            {
                "round": it + 1,
                "n_labeled": len(labeled_idx),
                "RMSE_val": rmse_val,
                "R2_val": r2_val,
                "RMSE_test": rmse_test,
                "R2_test": r2_test,
                "retrieval_rate_test": retrieval_rate_test,
                "top_retrieval": top_retrieval,
                "scaffold_retrieval": scaffold_retrieval,
            }
        )

        # Select the next batch
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean, std = gp_model.predict(X_unl_pca, return_std=True)

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "PI":
            new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# modified for exp A (fit scalers once)
def run_GNN_gp_active_learning(
    train_list,
    val_list,
    test_list,
    smiles_pool,
    save_dir,
    GNN="Chemprop",
    epochs=50,
    batch_size=50,
    sec_repr=None,
    seed=42,
    strategy="EI",
    n_initial=200,
    n_iterations=15,
    n_batch=50,
):
    np.random.seed(seed)
    init_idx = np.random.choice(len(train_list), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

    # use RAW (unscaled) y for top_idx/scaffold stats
    y_pool_raw = np.array([data.y.item() for data in train_list])
    top_idx = np.argsort(y_pool_raw)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    
    # Experiment A: scale once
    train_list_s, val_list_s, test_list_s, feat_scaler_global, tgt_scaler_global = scale_splits_once(
        train_list, val_list, test_list
    )

    history = []

    for it in range(n_iterations):
        # Train GNN on labeled subset, but using pre-scaled splits
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
            train_list_s,
            val_list_s,
            test_list_s,
            labeled_idx,
            save_dir,
            GNN,
            epochs,
            batch_size,
            seed,
            sec_repr=sec_repr,
            # Experiment A controls (requires companion change in run_GNN_on_round)
            tgt_scaler=tgt_scaler_global,
            skip_scaling=True,
        )

        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        print("Data representation shape:", X_train_al.shape, flush=True)

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = gp_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = gp_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if (strategy == "EI" or strategy == "PI") else None
        retrieval_rate_test = retrieval_rate(
            gp_model=gp_model,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            y_best=y_best,
            beta=2.0,
            xi=0.01,
        )

        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (n_scaffolds_labeled / float(n_scaffolds_total)) if n_scaffolds_total > 0 else 0.0

        history.append(
            {
                "round": it + 1,
                "n_labeled": len(labeled_idx),
                "RMSE_val": rmse_val,
                "R2_val": r2_val,
                "RMSE_test": rmse_test,
                "R2_test": r2_test,
                "retrieval_rate_test": retrieval_rate_test,
                "top_retrieval": top_retrieval,
                "scaffold_retrieval": scaffold_retrieval,
            }
        )

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean, std = gp_model.predict(X_unl_pca, return_std=True)

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "PI":
            new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_gp_once(X_train, y_train, X_val, y_val, X_test, y_test, seed):
    """
    Baseline: No AL, only use the train set to train a GP
    """
    gp_model, pca_model, _ = train_gaussian_process(
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        n_components=min(50, X_train.shape[1]),
        random_state=seed,
    )

    X_val_pca = pca_model.transform(X_val)
    y_val_pred = gp_model.predict(X_val_pca)
    rmse_val = root_mean_squared_error(y_val, y_val_pred)
    r2_val = r2_score(y_val, y_val_pred)

    X_test_pca = pca_model.transform(X_test)
    y_test_pred = gp_model.predict(X_test_pca)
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


from sklearn.ensemble import RandomForestRegressor



# Random Forest training + utils
def train_random_forest(
    X_train,
    X_val,
    y_train,
    y_val,
    n_components=50,
    subset_size=None,
    random_state=42,
    n_estimators=300,
    max_depth=None,
):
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

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train_pca, y_train_sub)

    y_val_pred = rf.predict(X_val_pca)
    return rf, pca, y_val_pred


def rf_predict_mean_std(rf_model, X):
    all_tree_preds = np.stack([estimator.predict(X) for estimator in rf_model.estimators_], axis=0)
    mean = np.mean(all_tree_preds, axis=0)
    std = np.std(all_tree_preds, axis=0)
    return mean, std


def retrieval_rate_rf(
    rf_model,
    X_test,
    y_test,
    strategy,
    n_select,
    k_top,
    y_best=None,
    beta=2.0,
    xi=0.01,
):
    K = min(k_top, len(y_test))
    topk_idx = np.argsort(y_test)[:K]
    topk_set = set(topk_idx.tolist())

    unlabeled_idx = np.arange(len(y_test))
    mean, std = rf_predict_mean_std(rf_model, X_test)

    if strategy == "random":
        new_idx = acquisition_random(unlabeled_idx, n_select)
    elif strategy == "greedy":
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)
    elif strategy == "UCB":
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)
    elif strategy == "EI":
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    elif strategy == "PI":
        new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0


def run_rf_active_learning(
    X_pool,
    y_pool,
    X_val,
    y_val,
    X_test,
    y_test,
    smiles_pool,
    seed,
    strategy="EI",
    n_initial=200,
    n_iterations=15,
    n_batch=50,
    n_estimators=300,
    max_depth=None,
):
    np.random.seed(seed)
    init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    print("Data representation shape:", X_pool.shape, flush=True)

    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        rf_model, pca_model, _ = train_random_forest(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
            n_estimators=n_estimators,
            max_depth=max_depth,
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = rf_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = rf_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if strategy in ("EI", "PI") else None
        retrieval_rate_test = retrieval_rate_rf(
            rf_model=rf_model,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            y_best=y_best,
            beta=2.0,
            xi=0.01,
        )

        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = (top_found / float(len(top_idx_set))) if len(top_idx_set) > 0 else 0.0

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (n_scaffolds_labeled / float(n_scaffolds_total)) if n_scaffolds_total > 0 else 0.0

        history.append(
            {
                "round": it + 1,
                "n_labeled": len(labeled_idx),
                "RMSE_val": rmse_val,
                "R2_val": r2_val,
                "RMSE_test": rmse_test,
                "R2_test": r2_test,
                "retrieval_rate_test": retrieval_rate_test,
                "top_retrieval": top_retrieval,
                "scaffold_retrieval": scaffold_retrieval,
            }
        )

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean_unl, std_unl = rf_predict_mean_std(rf_model, X_unl_pca)

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean_unl, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean_unl, std_unl, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "PI":
            new_idx = acquisition_pi(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history



# Experiment A: modified (scalers fit ONCE)
def run_GNN_rf_active_learning(
    train_list,
    val_list,
    test_list,
    smiles_pool,
    save_dir,
    GNN="Chemprop",
    epochs=50,
    batch_size=50,
    sec_repr=None,
    seed=42,
    strategy="EI",
    n_initial=200,
    n_iterations=15,
    n_batch=50,
    n_estimators=300,
    max_depth=None,
):
    np.random.seed(seed)
    init_idx = np.random.choice(len(train_list), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

    # RAW y for top_idx (unscaled)
    y_pool_raw = np.array([data.y.item() for data in train_list])
    top_idx = np.argsort(y_pool_raw)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    
    # Experiment A: scale once
    train_list_s, val_list_s, test_list_s, feat_scaler_global, tgt_scaler_global = scale_splits_once(
        train_list, val_list, test_list
    )

    history = []

    for it in range(n_iterations):
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
            train_list_s,
            val_list_s,
            test_list_s,
            labeled_idx,
            save_dir,
            GNN,
            epochs,
            batch_size,
            seed,
            sec_repr=sec_repr,
            # Experiment A controls (requires companion change in run_GNN_on_round)
            tgt_scaler=tgt_scaler_global,
            skip_scaling=True,
        )

        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        print("Data representation shape:", X_train_al.shape, flush=True)

        rf_model, pca_model, _ = train_random_forest(
            X_train=X_train_al,
            X_val=X_val,
            y_train=y_train_al,
            y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            random_state=seed + it,
            n_estimators=n_estimators,
            max_depth=max_depth,
        )

        X_val_pca = pca_model.transform(X_val)
        y_val_pred = rf_model.predict(X_val_pca)
        rmse_val = root_mean_squared_error(y_val, y_val_pred)
        r2_val = r2_score(y_val, y_val_pred)

        X_test_pca = pca_model.transform(X_test)
        y_pred_test = rf_model.predict(X_test_pca)
        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)

        y_best = np.min(y_train_al) if strategy in ("EI", "PI") else None
        retrieval_rate_test = retrieval_rate_rf(
            rf_model=rf_model,
            X_test=X_test_pca,
            y_test=y_test,
            strategy=strategy,
            n_select=n_batch,
            k_top=n_batch,
            y_best=y_best,
            beta=2.0,
            xi=0.01,
        )

        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = (top_found / float(len(top_idx_set))) if len(top_idx_set) > 0 else 0.0

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (n_scaffolds_labeled / float(n_scaffolds_total)) if n_scaffolds_total > 0 else 0.0

        history.append(
            {
                "round": it + 1,
                "n_labeled": len(labeled_idx),
                "RMSE_val": rmse_val,
                "R2_val": r2_val,
                "RMSE_test": rmse_test,
                "R2_test": r2_test,
                "retrieval_rate_test": retrieval_rate_test,
                "top_retrieval": top_retrieval,
                "scaffold_retrieval": scaffold_retrieval,
            }
        )

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean_unl, std_unl = rf_predict_mean_std(rf_model, X_unl_pca)

        if strategy == "random":
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == "greedy":
            new_idx = acquisition_greedy(mean_unl, unlabeled_idx, n_batch)
        elif strategy == "UCB":
            new_idx = acquisition_ucb(mean_unl, std_unl, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == "EI":
            new_idx = acquisition_ei(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == "PI":
            new_idx = acquisition_pi(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_rf_once(X_train, y_train, X_val, y_val, X_test, y_test, seed, n_estimators=300, max_depth=None):
    rf_model, pca_model, _ = train_random_forest(
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        n_components=min(50, X_train.shape[1]),
        random_state=seed,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )

    X_val_pca = pca_model.transform(X_val)
    y_val_pred = rf_model.predict(X_val_pca)
    rmse_val = root_mean_squared_error(y_val, y_val_pred)
    r2_val = r2_score(y_val, y_val_pred)

    X_test_pca = pca_model.transform(X_test)
    y_test_pred = rf_model.predict(X_test_pca)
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
