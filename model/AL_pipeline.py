import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, root_mean_squared_error

from data_tools.dataset import get_scaffold
from model.GNN_pipeline import run_GNN_on_round
from acquisition.acq_func import (acquisition_random,
                                  acquisition_greedy,
                                  acquisition_ucb,
                                  acquisition_ei)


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


def retrieval_rate(gp_model, X_test, y_test,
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
    mean, std = gp_model.predict(X_test, return_std=True)

    if strategy == 'random':
        new_idx = acquisition_random(unlabeled_idx, n_select)
    elif strategy == 'greedy':
        new_idx = acquisition_greedy(mean, unlabeled_idx, n_select)
    elif strategy == 'UCB':
        new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_select, beta=beta)
    elif strategy == 'EI':
        new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_select, xi=xi)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hit = sum(int(i) in topk_set for i in new_idx)
    return float(hit) / float(len(new_idx)) if len(new_idx) > 0 else 0.0


def run_gp_active_learning(X_pool, y_pool, X_val, y_val,
                           X_test, y_test, smiles_pool, seed, strategy='EI',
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

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            # subset_size=1000,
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

        y_best = np.min(y_train_al) if strategy == 'EI' else None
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
        mean, std = gp_model.predict(X_unl_pca, return_std=True)

        # Extend acquisition functions here
        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


def run_GNN_gp_active_learning(train_list, val_list, test_list, smiles_pool,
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

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
            n_components=min(50, X_train_al.shape[1]),
            # subset_size=1000,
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

        y_best = np.min(y_train_al) if strategy == 'EI' else None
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
        mean, std = gp_model.predict(X_unl_pca, return_std=True)

        # Extend acquisition functions here
        if strategy == 'random':
            new_idx = acquisition_random(unlabeled_idx, n_batch)
        elif strategy == 'greedy':
            new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
        elif strategy == 'UCB':
            new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
        elif strategy == 'EI':
            new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        labeled_idx.extend(new_idx)
        unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

    return history


# def run_FM_gp_active_learning(
#     train_set, val_set, test_set,
#     save_dir,
#     model_key="chemberta",
#     seed=42, strategy="EI",
#     n_initial=200, n_iterations=15, n_batch=50,
#     fm_epochs=5, fm_lr=2e-5, fm_batch_size=32,
#     embed_batch_size=64, max_length=512,
# ):
#     import numpy as np
#     import pandas as pd
#     import torch

#     from utils.fm_utils import encode_smiles_mean_pooled
#     from model.FM_pipeline import fine_tune_encoder_once

#     np.random.seed(seed)
#     init_idx = np.random.choice(len(train_set), n_initial, replace=False)
#     labeled_idx = list(init_idx)
#     unlabeled_idx = [i for i in range(len(train_set)) if i not in labeled_idx]

#     # y arrays
#     y_pool = np.array([data["y"] for data in train_set], dtype=np.float32)
#     y_val = np.array([data["y"] for data in val_set], dtype=np.float32)
#     y_test = np.array([data["y"] for data in test_set], dtype=np.float32)

#     # SMILES lists
#     smiles_pool = pd.Series([data["smiles"] for data in train_set])
#     train_smiles = [data["smiles"] for data in train_set]
#     val_smiles = [data["smiles"] for data in val_set]
#     test_smiles = [data["smiles"] for data in test_set]

#     # ----- (A) Fine-tune once on initial labeled set -----
#     init_smiles = [train_smiles[i] for i in labeled_idx]
#     init_y = y_pool[labeled_idx]

#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     tokenizer, ft_encoder = fine_tune_encoder_once(
#         model_key=model_key,
#         init_smiles=init_smiles,
#         init_y=init_y,
#         device=device,
#         lr=fm_lr,
#         epochs=fm_epochs,
#         batch_size=fm_batch_size,
#         max_length=max_length,
#     )

#     # ----- (B) Embed once for all sets with frozen encoder -----
#     X_pool = encode_smiles_mean_pooled(
#         train_smiles, tokenizer, ft_encoder, device=device,
#         batch_size=embed_batch_size, max_length=max_length
#     )
#     X_val = encode_smiles_mean_pooled(
#         val_smiles, tokenizer, ft_encoder, device=device,
#         batch_size=embed_batch_size, max_length=max_length
#     )
#     X_test = encode_smiles_mean_pooled(
#         test_smiles, tokenizer, ft_encoder, device=device,
#         batch_size=embed_batch_size, max_length=max_length
#     )

#     # ----- the rest: GP-based AL loop (no FM updates) -----
#     top_idx = np.argsort(y_pool)[:n_batch]
#     top_idx_set = set(top_idx.tolist())

#     all_scaffolds = set(smiles_pool.apply(get_scaffold))
#     n_scaffolds_total = len(all_scaffolds)

#     history = []

#     for it in range(n_iterations):
#         X_train_al = X_pool[labeled_idx]
#         y_train_al = y_pool[labeled_idx]

#         gp_model, pca_model, _ = train_gaussian_process(
#             X_train=X_train_al, X_val=X_val,
#             y_train=y_train_al, y_val=y_val,
#             n_components=min(50, X_train_al.shape[1]),
#             random_state=seed + it
#         )

#         X_val_pca = pca_model.transform(X_val)
#         y_val_pred = gp_model.predict(X_val_pca)
#         rmse_val = root_mean_squared_error(y_val, y_val_pred)
#         r2_val = r2_score(y_val, y_val_pred)

#         X_test_pca = pca_model.transform(X_test)
#         y_pred_test = gp_model.predict(X_test_pca)
#         rmse_test = root_mean_squared_error(y_test, y_pred_test)
#         r2_test = r2_score(y_test, y_pred_test)

#         y_best = np.min(y_train_al) if strategy == "EI" else None
#         retrieval_rate_test = retrieval_rate(
#             gp_model=gp_model,
#             X_test=X_test_pca,
#             y_test=y_test,
#             strategy=strategy,
#             n_select=n_batch,
#             k_top=n_batch,
#             y_best=y_best,
#             beta=2.0,
#             xi=0.01,
#         )

#         top_found = len(set(labeled_idx).intersection(top_idx_set))
#         top_retrieval = top_found / float(len(top_idx_set)) if len(top_idx_set) > 0 else 0.0

#         scaffolds_labeled = set(smiles_pool.iloc[labeled_idx].apply(get_scaffold))
#         scaffold_retrieval = (len(scaffolds_labeled) / float(n_scaffolds_total)) if n_scaffolds_total > 0 else 0.0

#         history.append({
#             "round": it + 1,
#             "n_labeled": len(labeled_idx),
#             "RMSE_val": rmse_val,
#             "R2_val": r2_val,
#             "RMSE_test": rmse_test,
#             "R2_test": r2_test,
#             "retrieval_rate_test": retrieval_rate_test,
#             "top_retrieval": top_retrieval,
#             "scaffold_retrieval": scaffold_retrieval,
#         })

#         if len(unlabeled_idx) == 0:
#             break

#         X_unl = X_pool[unlabeled_idx]
#         X_unl_pca = pca_model.transform(X_unl)
#         mean, std = gp_model.predict(X_unl_pca, return_std=True)

#         if strategy == "random":
#             new_idx = acquisition_random(unlabeled_idx, n_batch)
#         elif strategy == "greedy":
#             new_idx = acquisition_greedy(mean, unlabeled_idx, n_batch)
#         elif strategy == "UCB":
#             new_idx = acquisition_ucb(mean, std, unlabeled_idx, n_batch, beta=2.0)
#         elif strategy == "EI":
#             new_idx = acquisition_ei(mean, std, y_best, unlabeled_idx, n_batch, xi=0.01)
#         else:
#             raise ValueError(f"Unknown strategy: {strategy}")

#         labeled_idx.extend(new_idx)
#         unlabeled_idx = [i for i in unlabeled_idx if i not in new_idx]

#     return history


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

        gp_model, pca_model, _ = train_gaussian_process(
            X_train=X_train_al, X_val=X_val,
            y_train=y_train_al, y_val=y_val,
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


def run_gp_once(X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                seed,
                ):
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
