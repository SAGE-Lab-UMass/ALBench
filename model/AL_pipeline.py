import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from rdkit import DataStructs

from data_tools.dataset import get_scaffold
from model.GNN_pipeline import run_GNN_on_round
try:
    from model.RF_committee import RandomForestCommittee
except ImportError:
    RandomForestCommittee = None
from acquisition.acq_func import (acquisition_random,
                                  acquisition_greedy,
                                  acquisition_ucb,
                                  acquisition_entropy,
                                  acquisition_bald,
                                  acquisition_ei,
                                  acquisition_pi,
                                  acquisition_entropy_gaussian,
                                  acquisition_maxsim_novelty_ecfp,
                                  acquisition_novelty_uncertainty_ecfp,
                                  acquisition_novelty_uncertainty_addition,
                                  acquisition_variance_reduction_gp,
                                  acquisition_novelty_variance_reduction_ecfp,
                                  acquisition_novelty_uncertainty_filter,
                                  acquisition_variance_reduction_novelty_ecfp
                                  )



def batch_test_tanimoto_stats(selected_idx, X_pool_ecfp, X_test_ecfp):
    """
    For selected training-pool molecules, compute closeness to the test distribution.

    Similarity = max Tanimoto similarity to any test molecule.
    Distance = 1 - similarity.
    """
    if X_pool_ecfp is None or X_test_ecfp is None:
        return {
            "batch_mean_nn_test_tanimoto_sim": None,
            "batch_mean_nn_test_tanimoto_dist": None,
            "batch_median_nn_test_tanimoto_dist": None,
            "batch_min_nn_test_tanimoto_dist": None,
            "batch_q10_nn_test_tanimoto_dist": None,
            "batch_q25_nn_test_tanimoto_dist": None,
            "batch_max_nn_test_tanimoto_sim": None,
            "batch_top5_mean_nn_test_tanimoto_sim": None,
            "batch_top10_mean_nn_test_tanimoto_sim": None,
            "batch_frac_nn_test_sim_ge_0p4": None,
            "batch_frac_nn_test_sim_ge_0p5": None,
            "batch_frac_nn_test_sim_ge_0p6": None,
        }

    nn_sims = []

    for i in selected_idx:
        sims = DataStructs.BulkTanimotoSimilarity(X_pool_ecfp[i], X_test_ecfp)
        nn_sims.append(max(sims))

    nn_sims = np.array(nn_sims)
    nn_dists = 1.0 - nn_sims

    sims_sorted_desc = np.sort(nn_sims)[::-1]

    k5 = min(5, len(sims_sorted_desc))
    k10 = min(10, len(sims_sorted_desc))

    return {
        "batch_mean_nn_test_tanimoto_sim": float(np.mean(nn_sims)),
        "batch_mean_nn_test_tanimoto_dist": float(np.mean(nn_dists)),
        "batch_median_nn_test_tanimoto_dist": float(np.median(nn_dists)),

        # Tail metrics: does this batch contain very test-like molecules?
        "batch_min_nn_test_tanimoto_dist": float(np.min(nn_dists)),
        "batch_q10_nn_test_tanimoto_dist": float(np.quantile(nn_dists, 0.10)),
        "batch_q25_nn_test_tanimoto_dist": float(np.quantile(nn_dists, 0.25)),
        "batch_max_nn_test_tanimoto_sim": float(np.max(nn_sims)),
        "batch_top5_mean_nn_test_tanimoto_sim": float(np.mean(sims_sorted_desc[:k5])),
        "batch_top10_mean_nn_test_tanimoto_sim": float(np.mean(sims_sorted_desc[:k10])),

        # Threshold metrics: how many selected molecules are meaningfully close?
        "batch_frac_nn_test_sim_ge_0p4": float(np.mean(nn_sims >= 0.4)),
        "batch_frac_nn_test_sim_ge_0p5": float(np.mean(nn_sims >= 0.5)),
        "batch_frac_nn_test_sim_ge_0p6": float(np.mean(nn_sims >= 0.6)),
    }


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
        if RandomForestCommittee is None:
            raise ImportError(
                "model_type='rf' requires model/RF_committee.py "
                "(RandomForestCommittee), which is not present in this repo."
            )
        sg_model = RandomForestCommittee(
            n_forests=30,
            n_estimators=50,
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=8,
            max_features='0.8',
            bootstrap=True,
            forest_bootstrap_size=0.7,
            random_state=random_state
        )
    elif model_type == "rf_single":
        sg_model = RandomForestRegressor(
            n_estimators=1200,
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=8,
            max_features='sqrt',
            bootstrap=True,
            random_state=random_state,
            n_jobs=-1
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


def rf_predict_mean_std_committee(rf_committee, X):
    """
    Approximate predictive mean and std from a RandomForestCommittee
    using the per-forest predictions.
    """
    # shape: (n_forests, n_samples)
    all_forest_preds = np.stack(
        [rf.predict(X) for rf in rf_committee.forests],
        axis=0
    )
    mean = np.mean(all_forest_preds, axis=0)
    std = np.std(all_forest_preds, axis=0)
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
                   y_best=None, beta=2.0, xi=0.01,
                   X_pool_ecfp=None, X_test_ecfp=None,
                   labeled_idx=None, weight_novelty=0.5,
                   novelty_top_k=None):
    """
    Compute retrieval rate on the test set:
        - Top-K is determined by sorting y_test from low to high
        - Select n_select samples from test set using the current model + acquisition function
        - Return the proportion of hits in Top-K

    For novelty-based strategies:
        - X_pool_ecfp corresponds to fingerprints of the *training pool*
        - X_test_ecfp corresponds to fingerprints of the *test candidates*
        - labeled_idx refers to indices in the training pool
    """
    K = min(k_top, len(y_test))
    topk_idx = np.argsort(y_test)[:K]
    topk_set = set(topk_idx.tolist())

    unlabeled_idx = np.arange(len(y_test))

    if model_type == "gp":
        mean, std = sg_model.predict(X_test, return_std=True)
    elif model_type == "rf":
        mean, std = rf_predict_mean_std_committee(sg_model, X_test)
    elif model_type == "rf_single":
        mean, std = rf_predict_mean_std(sg_model, X_test)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if strategy == 'random':
        new_idx = acquisition_random(unlabeled_idx, n_select)

    elif strategy == 'greedy':
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)

    elif strategy == 'UCB':
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)

    elif strategy == 'EI':
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)

    elif strategy == 'PI':
        new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_select, xi=xi)

    elif strategy == 'entropy':
        new_idx = acquisition_entropy(std, unlabeled_idx, n_select)

    elif strategy == 'variance_reduction':
        if model_type != "gp":
            raise ValueError("variance_reduction is only implemented for model_type='gp'.")
        new_idx = acquisition_variance_reduction_gp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
        )

    elif strategy == 'novelty':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_maxsim_novelty_ecfp(
            fps_labeled,
            fps_unlabeled,
            unlabeled_idx,
            n_select
        )
    elif strategy == 'novelty_uncertainty':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_ecfp(
            std=std,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
        )

    elif strategy == 'novelty_uncertainty_addition':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty_addition acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty_addition acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_addition(
            std=std,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            weight_novelty=weight_novelty,
        )

    elif strategy == 'novelty_variance_reduction':
        if model_type != "gp":
            raise ValueError("novelty_variance_reduction is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_variance_reduction acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_variance_reduction acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("novelty_variance_reduction acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_variance_reduction_ecfp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
            prefilter_k=novelty_top_k,
        )
    elif strategy == 'variance_reduction_novelty':
        if model_type != "gp":
            raise ValueError("variance_reduction_novelty is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("variance_reduction_novelty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("variance_reduction_novelty acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("variance_reduction_novelty acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_variance_reduction_novelty_ecfp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
            prefilter_k=novelty_top_k,
        )
    elif strategy == 'novelty_uncertainty_filter':
        if model_type != "gp":
            raise ValueError("novelty_uncertainty_filter is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_filter(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            prefilter_k=novelty_top_k,
        )

    elif strategy == 'variance_reduction':
        if model_type != "gp":
            raise ValueError("variance_reduction is only implemented for model_type='gp'.")
        new_idx = acquisition_variance_reduction_gp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
        )

    elif strategy == 'novelty':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_maxsim_novelty_ecfp(
            fps_labeled,
            fps_unlabeled,
            unlabeled_idx,
            n_select
        )
    elif strategy == 'novelty_uncertainty':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_ecfp(
            std=std,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
        )

    elif strategy == 'novelty_uncertainty_addition':
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty_addition acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty_addition acquisition requires labeled_idx.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_addition(
            std=std,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            weight_novelty=weight_novelty,
        )

    elif strategy == 'novelty_variance_reduction':
        if model_type != "gp":
            raise ValueError("novelty_variance_reduction is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_variance_reduction acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_variance_reduction acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("novelty_variance_reduction acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_variance_reduction_ecfp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
            prefilter_k=novelty_top_k,
        )
    elif strategy == 'variance_reduction_novelty':
        if model_type != "gp":
            raise ValueError("variance_reduction_novelty is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("variance_reduction_novelty acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("variance_reduction_novelty acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("variance_reduction_novelty acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_variance_reduction_novelty_ecfp(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            tau2=sg_model.kernel_.k2.noise_level,
            prefilter_k=novelty_top_k,
        )
    elif strategy == 'novelty_uncertainty_filter':
        if model_type != "gp":
            raise ValueError("novelty_uncertainty_filter is only implemented for model_type='gp'.")
        if X_pool_ecfp is None or X_test_ecfp is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires both X_pool_ecfp and X_test_ecfp.")
        if labeled_idx is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires labeled_idx.")
        if novelty_top_k is None:
            raise ValueError("novelty_uncertainty_filter acquisition requires novelty_top_k.")

        fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
        fps_unlabeled = list(X_test_ecfp)

        new_idx = acquisition_novelty_uncertainty_filter(
            gp_model=sg_model,
            X_unlabeled=X_test,
            fps_labeled=fps_labeled,
            fps_unlabeled=fps_unlabeled,
            unlabeled_idx=unlabeled_idx,
            batch_size=n_select,
            prefilter_k=novelty_top_k,
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0

def run_active_learning(X_pool, y_pool, X_val, y_val, X_test, y_test,
                           smiles_pool, model_type, seed, strategy='EI',
                           n_initial=200, n_iterations=15, n_batch=50,
                           X_pool_ecfp=None, X_test_ecfp=None,
                           weight_novelty=0.5, novelty_top_k=None):
    np.random.seed(seed)
    init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    print("Train representation shape:", X_pool.shape)
    print("Val representation shape:", X_val.shape)
    print("Test representation shape:", X_test.shape)

    # top_retrieval, scaffold_retrieval
    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        if it == n_iterations - 1:
            print("Total trained samples used:", len(X_train_al))
            print("Total trained scaffolds used:", len(set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))))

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

        y_best = np.min(y_train_al) if (strategy == 'EI' or strategy == 'PI') else None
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
            X_pool_ecfp=X_pool_ecfp,
            X_test_ecfp=X_test_ecfp,
            labeled_idx=labeled_idx,
            weight_novelty=weight_novelty,
            novelty_top_k=novelty_top_k,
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
            mean, std = rf_predict_mean_std_committee(sg_model, X_unl_pca)
        elif model_type == "rf_single":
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
        elif strategy == 'PI':
            new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        elif strategy == 'variance_reduction':
            if model_type != "gp":
                raise ValueError("variance_reduction is only implemented for model_type='gp'.")
            new_idx = acquisition_variance_reduction_gp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
            )
        elif strategy == "novelty":
            if X_pool_ecfp is None:
                raise ValueError("novelty acquisition requires X_pool_ecfp (list of RDKit BitVects).")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_maxsim_novelty_ecfp(
                fps_labeled,
                fps_unlabeled,
                unlabeled_idx,
                n_batch
            )
        elif strategy == 'novelty_uncertainty':
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty acquisition requires labeled_idx.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_ecfp(
                std=std,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
            )
        elif strategy == 'novelty_uncertainty_addition':
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty_addition acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty_addition acquisition requires labeled_idx.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_addition(
                std=std,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                weight_novelty=weight_novelty,
            )
        elif strategy == 'novelty_variance_reduction':
            if model_type != "gp":
                raise ValueError("novelty_variance_reduction is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("novelty_variance_reduction acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_variance_reduction acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("novelty_variance_reduction acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_variance_reduction_ecfp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
                prefilter_k=novelty_top_k,
            )
        elif strategy == 'variance_reduction_novelty':
            if model_type != "gp":
                raise ValueError("variance_reduction_novelty is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("variance_reduction_novelty acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("variance_reduction_novelty acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("variance_reduction_novelty acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_variance_reduction_novelty_ecfp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
                prefilter_k=novelty_top_k,
            )
        elif strategy == 'novelty_uncertainty_filter':
            if model_type != "gp":
                raise ValueError("novelty_uncertainty_filter is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_filter(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                prefilter_k=novelty_top_k,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        test_dist_stats = batch_test_tanimoto_stats(
            selected_idx=new_idx,
            X_pool_ecfp=X_pool_ecfp,
            X_test_ecfp=X_test_ecfp,
        )

        history[-1].update(test_dist_stats)

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_FM_gp_active_learning(
    train_set, val_set, test_set,
    save_dir,
    model_key="chemberta",
    seed=42, strategy="EI",
    n_initial=200, n_iterations=15, n_batch=50,
    fm_epochs=50, fm_lr=2e-5, fm_batch_size=32,
    embed_batch_size=64, max_length=512,
    patience=5,
    reset_each_round=True,   # False: warm-start; True: cold-start
):
    import numpy as np
    import pandas as pd
    import torch

    from utils.fm_utils import encode_smiles_mean_pooled
    from model.FM_pipeline import fine_tune_encoder_once

    np.random.seed(seed)
    init_idx = np.random.choice(len(train_set), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_set)) if i not in labeled_idx]

    # y arrays
    y_pool = np.array([data["y"] for data in train_set], dtype=np.float32)
    y_val = np.array([data["y"] for data in val_set], dtype=np.float32)
    y_test = np.array([data["y"] for data in test_set], dtype=np.float32)

    # SMILES lists
    smiles_pool = pd.Series([data["smiles"] for data in train_set])
    train_smiles = [data["smiles"] for data in train_set]
    val_smiles = [data["smiles"] for data in val_set]
    test_smiles = [data["smiles"] for data in test_set]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # For warm-start: save tokenizer/encoder from the last round
    tokenizer = None
    ft_encoder = None

    # top/scaffold stats
    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())
    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):

        # ---- (A) Fine-tune FM on CURRENT labeled set ----
        cur_smiles = [train_smiles[i] for i in labeled_idx]
        cur_y = y_pool[labeled_idx]

        if reset_each_round:
            tokenizer, ft_encoder = fine_tune_encoder_once(
                model_key=model_key,
                init_smiles=cur_smiles,
                init_y=cur_y,
                val_smiles=val_smiles,
                val_y=y_val,
                device=device,
                lr=fm_lr,
                epochs=fm_epochs,
                batch_size=fm_batch_size,
                max_length=max_length,
                patience=patience,
                tokenizer=None,
                encoder=None,
            )
        else:
            # warm-start: continue training from previous round encoder
            tokenizer, ft_encoder = fine_tune_encoder_once(
                model_key=model_key,
                init_smiles=cur_smiles,
                init_y=cur_y,
                device=device,
                lr=fm_lr,
                epochs=fm_epochs,
                batch_size=fm_batch_size,
                max_length=max_length,
                tokenizer=tokenizer,
                encoder=ft_encoder,
            )

        # ---- (B) Re-embed pool/val/test with the updated encoder ----
        X_pool = encode_smiles_mean_pooled(
            train_smiles, tokenizer, ft_encoder, device=device,
            batch_size=embed_batch_size, max_length=max_length
        )
        X_val = encode_smiles_mean_pooled(
            val_smiles, tokenizer, ft_encoder, device=device,
            batch_size=embed_batch_size, max_length=max_length
        )
        X_test = encode_smiles_mean_pooled(
            test_smiles, tokenizer, ft_encoder, device=device,
            batch_size=embed_batch_size, max_length=max_length
        )

        # ---- (C) GP-based AL round (unchanged) ----
        X_train_al = X_pool[labeled_idx]
        y_train_al = y_pool[labeled_idx]

        # Adapted to main's refactored API: train_gaussian_process ->
        # train_surrogate_model(..., model_type="gp", ...) (same return tuple).
        gp_model, pca_model, _ = train_surrogate_model(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            model_type="gp",
            n_components=min(50, X_train_al.shape[1]),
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

        y_best = np.min(y_train_al) if strategy == "EI" else None
        # Adapted to main's refactored retrieval_rate signature
        # (sg_model + model_type as the first two args).
        retrieval_rate_test = retrieval_rate(
            sg_model=gp_model,
            model_type="gp",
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
        scaffold_retrieval = (
            len(scaffolds_labeled) / float(n_scaffolds_total)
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
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_GNN_active_learning(train_list, val_list, test_list, smiles_pool, model_type,
                               save_dir, GNN="Chemprop", epochs=50, batch_size=50,
                               sec_repr=None, seed=42, strategy='EI',
                               n_initial=200, n_iterations=15, n_batch=50,
                               X_pool_ecfp=None, X_test_ecfp=None,
                               weight_novelty=0.5, novelty_top_k=None):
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
            X_pool_ecfp=X_pool_ecfp,
            X_test_ecfp=X_test_ecfp,
            labeled_idx=labeled_idx,
            weight_novelty=weight_novelty,
            novelty_top_k=novelty_top_k,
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
            mean, std = rf_predict_mean_std_committee(sg_model, X_unl_pca)
        elif model_type == "rf_single":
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
        elif strategy == 'PI':
            new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy(std, unlabeled_idx, n_batch)
        elif strategy == 'variance_reduction':
            if model_type != "gp":
                raise ValueError("variance_reduction is only implemented for model_type='gp'.")
            new_idx = acquisition_variance_reduction_gp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
            )
        elif strategy == "novelty":
            if X_pool_ecfp is None:
                raise ValueError("novelty acquisition requires X_pool_ecfp (list of RDKit BitVects).")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_maxsim_novelty_ecfp(
                fps_labeled,
                fps_unlabeled,
                unlabeled_idx,
                n_batch
            )
        elif strategy == 'novelty_uncertainty':
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty acquisition requires labeled_idx.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_ecfp(
                std=std,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
            )
        elif strategy == 'novelty_uncertainty_addition':
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty_addition acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty_addition acquisition requires labeled_idx.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_addition(
                std=std,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                weight_novelty=weight_novelty,
            )
        elif strategy == 'novelty_variance_reduction':
            if model_type != "gp":
                raise ValueError("novelty_variance_reduction is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("novelty_variance_reduction acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_variance_reduction acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("novelty_variance_reduction acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_variance_reduction_ecfp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
                prefilter_k=novelty_top_k,
            )
        elif strategy == 'variance_reduction_novelty':
            if model_type != "gp":
                raise ValueError("variance_reduction_novelty is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("variance_reduction_novelty acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("variance_reduction_novelty acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("variance_reduction_novelty acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_variance_reduction_novelty_ecfp(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                tau2=sg_model.kernel_.k2.noise_level,
                prefilter_k=novelty_top_k,
            )
        elif strategy == 'novelty_uncertainty_filter':
            if model_type != "gp":
                raise ValueError("novelty_uncertainty_filter is only implemented for model_type='gp'.")
            if X_pool_ecfp is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires X_pool_ecfp.")
            if labeled_idx is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires labeled_idx.")
            if novelty_top_k is None:
                raise ValueError("novelty_uncertainty_filter acquisition requires novelty_top_k.")

            fps_labeled = [X_pool_ecfp[i] for i in labeled_idx]
            fps_unlabeled = [X_pool_ecfp[i] for i in unlabeled_idx]

            new_idx = acquisition_novelty_uncertainty_filter(
                gp_model=sg_model,
                X_unlabeled=X_unl_pca,
                fps_labeled=fps_labeled,
                fps_unlabeled=fps_unlabeled,
                unlabeled_idx=unlabeled_idx,
                batch_size=n_batch,
                prefilter_k=novelty_top_k,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        test_dist_stats = batch_test_tanimoto_stats(
            selected_idx=new_idx,
            X_pool_ecfp=X_pool_ecfp,
            X_test_ecfp=X_test_ecfp,
        )

        history[-1].update(test_dist_stats)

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


from sklearn.ensemble import RandomForestRegressor




# -----------------------------
# Random Forest training + utils
# -----------------------------

def train_random_forest(
    X_train,
    X_val,
    y_train,
    y_val,
    n_components=50,
    subset_size=None,
    random_state=42,
    n_estimators=1200,
    min_samples_split=20,
    min_samples_leaf=8,
    max_features="sqrt",
    max_depth=12,
    bootstrap=True,
):
    """
    Train a RandomForestRegressor with an optional PCA preprocessing step.

    Returns
    -------
    rf : RandomForestRegressor
    pca : PCA
    y_val_pred : np.ndarray
    """
    subset_size = len(X_train) if subset_size is None else subset_size
    if len(X_train) > subset_size:
        idx = np.random.choice(len(X_train), subset_size, replace=False)
        X_train_sub = X_train[idx]
        y_train_sub = y_train[idx]
    else:
        X_train_sub, y_train_sub = X_train, y_train

    # PCA for dimensionality reduction (mirrors GP pipeline)
    pca = PCA(
        n_components=min(n_components, X_train_sub.shape[1]),
        random_state=random_state
    )
    X_train_pca = pca.fit_transform(X_train_sub)
    X_val_pca = pca.transform(X_val)

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=bootstrap,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train_pca, y_train_sub)

    y_val_pred = rf.predict(X_val_pca)
    return rf, pca, y_val_pred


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


# -------------------------------------------------
# Retrieval rate (copied logic, adapted for RF std)
# -------------------------------------------------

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
    """
    Compute retrieval rate on the test set using Random Forest:
        - Top-K is determined by sorting y_test from high to low (or low if minimizing)
        - Select n_select samples from test set using the current model + acquisition function
        - Return the proportion of hits in Top-K
    """
    K = min(k_top, len(y_test))
    # NOTE: assumes lower y is better (like your GP code)
    topk_idx = np.argsort(y_test)[:K]
    topk_set = set(topk_idx.tolist())

    unlabeled_idx = np.arange(len(y_test))
    mean, std = rf_predict_mean_std(rf_model, X_test)

    if strategy == 'random':
        new_idx = acquisition_random(unlabeled_idx, n_select)
    elif strategy == 'greedy':
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)
    elif strategy == 'UCB':
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)
    elif strategy == 'EI':
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    elif strategy == 'PI':
        new_idx = acquisition_pi(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    elif strategy == 'entropy':
        new_idx = acquisition_entropy_gaussian(std, unlabeled_idx, n_select)
    elif strategy == 'novelty':
        new_idx = acquisition_maxsim_novelty_ecfp(
            X_pool_ecfp[labeled_idx],
            X_pool_ecfp[unlabeled_idx],
            unlabeled_idx,
            n_select
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0


# ---------------------------------------
# Active Learning: RF on fixed descriptors
# ---------------------------------------

def run_rf_active_learning(
    X_pool,
    y_pool,
    X_val,
    y_val,
    X_test,
    y_test,
    smiles_pool,
    seed,
    strategy='EI',
    n_initial=200,
    n_iterations=15,
    n_batch=50,
    n_estimators=300,
    max_depth=None,
    X_pool_ecfp=None,
):
    """
    Active learning loop using RandomForestRegressor + acquisition functions.
    Mirrors run_gp_active_learning.
    """
    np.random.seed(seed)
    init_idx = np.random.choice(len(X_pool), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(X_pool.shape[0]) if i not in labeled_idx]

    print("Data representation shape:", X_pool.shape, flush=True)

    # Top-n_batch indices by y (assuming smaller is better)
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

        y_best = np.min(y_train_al) if strategy in ('ei', 'pi') else None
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

        # Top and scaffold retrieval
        top_found = len(set(labeled_idx).intersection(top_idx_set))
        top_retrieval = (
            top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0
        )

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (
            n_scaffolds_labeled / float(n_scaffolds_total)
            if n_scaffolds_total > 0
            else 0.0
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

        # Select next batch
        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean_unl, std_unl = rf_predict_mean_std(rf_model, X_unl_pca)

        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean_unl, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean_unl, std_unl, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'PI':
            new_idx = acquisition_pi(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy_gaussian(std_unl, unlabeled_idx, n_batch)
        elif strategy == "novelty":
            if X_pool_ecfp is None:
                raise ValueError("novelty acquisition requires X_pool_ecfp (ECFP fingerprints).")
            new_idx = acquisition_maxsim_novelty_ecfp(
                X_pool_ecfp[labeled_idx],
                X_pool_ecfp[unlabeled_idx],
                unlabeled_idx,
                n_batch
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# -----------------------------------------------
# Active Learning: RF + GNN representation rounds
# -----------------------------------------------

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
    strategy='EI',
    n_initial=200,
    n_iterations=15,
    n_batch=50,
    n_estimators=300,
    max_depth=None,
    X_pool_ecfp=None,
):
    """
    Active learning loop where each round:
      - Trains a GNN on train_list[labeled_idx]
      - Extracts representations X_pool, X_val, X_test
      - Trains an RF on those reps
      - Uses RF + acquisition function to pick new molecules
    Mirrors run_GNN_gp_active_learning.
    """
    np.random.seed(seed)
    init_idx = np.random.choice(len(train_list), n_initial, replace=False)
    labeled_idx = list(init_idx)
    unlabeled_idx = [i for i in range(len(train_list)) if i not in labeled_idx]

    y_pool = np.array([data.y.item() for data in train_list])
    top_idx = np.argsort(y_pool)[:n_batch]
    top_idx_set = set(top_idx.tolist())

    all_scaffolds = set(smiles_pool.apply(get_scaffold))
    n_scaffolds_total = len(all_scaffolds)

    history = []

    for it in range(n_iterations):
        X_pool, y_pool, X_val, y_val, X_test, y_test = run_GNN_on_round(
            train_list, val_list, test_list,
            labeled_idx, save_dir,
            GNN, epochs, batch_size,
            seed, sec_repr=sec_repr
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

        y_best = np.min(y_train_al) if strategy in ('ei', 'pi') else None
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
        top_retrieval = (
            top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0
        )

        scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
        n_scaffolds_labeled = len(scaffolds_labeled)
        scaffold_retrieval = (
            n_scaffolds_labeled / float(n_scaffolds_total)
            if n_scaffolds_total > 0
            else 0.0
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

        if len(unlabeled_idx) == 0:
            break

        X_unl = X_pool[unlabeled_idx]
        X_unl_pca = pca_model.transform(X_unl)
        mean_unl, std_unl = rf_predict_mean_std(rf_model, X_unl_pca)

        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean_unl, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean_unl, std_unl, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'PI':
            new_idx = acquisition_pi(mean_unl, std_unl, y_best, unlabeled_idx, n_batch, xi=0.01)
        elif strategy == 'entropy':
            new_idx = acquisition_entropy_gaussian(std_unl, unlabeled_idx, n_batch)
        elif strategy == "novelty":
            if X_pool_ecfp is None:
                raise ValueError("novelty acquisition requires X_pool_ecfp (ECFP fingerprints).")
            new_idx = acquisition_maxsim_novelty_ecfp(
                X_pool_ecfp[labeled_idx],
                X_pool_ecfp[unlabeled_idx],
                unlabeled_idx,
                n_batch
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# -----------------------
# Baseline: RF (no AL)
# -----------------------

def run_rf_once(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    seed,
    n_estimators=300,
    max_depth=None,
):
    """
    Baseline: No AL, only use the full train set to train an RF.
    Mirrors run_gp_once.
    """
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

    history = [{
        "round": 1,
        "n_labeled": int(len(X_train)),
        "RMSE_val": float(rmse_val),
        "R2_val": float(r2_val),
        "RMSE_test": float(rmse_test),
        "R2_test": float(r2_test),
    }]
    return history
