import numpy as np
from scipy.stats import randint

from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, DotProduct, WhiteKernel


def random_forest_ft(X, y, *, seed=42, n_iter=20, cv_splits=3, scoring='r2'):
    rf = RandomForestRegressor(
        random_state=seed,
        n_jobs=-1,
        oob_score=False,
        bootstrap=True
    )

    rf_search_space = {
        "n_estimators": randint(50, 200),
        "max_depth": [None] + list(range(5, 41, 5)),
        "min_samples_split": randint(2, 11),
        "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2"]  # lean choices for high-dim ECFP
        # Optional speed-up: "max_samples": uniform(0.6, 0.4)  # if sklearn >= 1.1
    }

    rf_search = RandomizedSearchCV(
        rf,
        rf_search_space,
        n_iter=n_iter,
        cv=KFold(n_splits=cv_splits, shuffle=True, random_state=seed),
        scoring=scoring,
        random_state=seed,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise"
    )

    rf_search.fit(X, y)
    return rf_search


def gaussian_process_ft(X, y, *, seed=42, n_iter=20, cv_splits=3, scoring='r2'):
    kernels = [
        RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3),
        Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-3),
        RationalQuadratic(alpha=1.0, length_scale=1.0) + WhiteKernel(noise_level=1e-3),
        DotProduct(sigma_0=1.0) + WhiteKernel(noise_level=1e-3),
    ]

    # original make_gpr_pipeline function
    gpr = GaussianProcessRegressor(
        kernel=kernels[0],
        alpha=1e-10,
        normalize_y=False,
        random_state=seed
    )
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("gpr", gpr)
    ])
    # Scale y
    base = TransformedTargetRegressor(
        regressor=pipe,
        transformer=StandardScaler(with_mean=True, with_std=True)
    )

    gpr_search_space = {
        "regressor__gpr__kernel": kernels,
        "regressor__gpr__n_restarts_optimizer": randint(0, 6),
    }

    noise_levels = np.logspace(-6, -2, 5)
    gpr_search_space["regressor__gpr__kernel"] = [
        (k.base_kernel + WhiteKernel(noise_level=n)) if hasattr(k, "base_kernel") else (k + WhiteKernel(noise_level=n))
        for k in [RBF(1.0), Matern(1.0, nu=1.5), RationalQuadratic(1.0, 1.0), DotProduct(1.0)]
        for n in noise_levels
    ]

    gpr_search = RandomizedSearchCV(
        base,
        gpr_search_space,
        n_iter=n_iter,
        cv=KFold(n_splits=cv_splits, shuffle=True, random_state=seed),
        scoring=scoring,
        random_state=seed,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise"
    )

    gpr_search.fit(X, y)
    return gpr_search


def build_best_model(X, y, model_type="gp", *, seed=42, n_iter=20, cv_splits=5, scoring="r2"):
    """
    Call the corresponding fine-tuning function (random_forest_ft / gaussian_process_ft) based on model_type.
    Print the best cross-validation score and parameters.
    Use best_params_ to construct the final RandomForestRegressor or GaussianProcessRegressor instance.

    Returns:
        model: The sklearn regressor with the best parameters set.
        # best_score: The best cross-validation r2 score.
        # best_params: A dictionary of the best parameters.
    """
    if model_type == "gp":
        cv_search = gaussian_process_ft(
            X, y,
            n_iter=n_iter,
            cv_splits=cv_splits,
            seed=seed,
            scoring=scoring
        )
    elif model_type == "rf":
        cv_search = random_forest_ft(
            X, y,
            n_iter=n_iter,
            cv_splits=cv_splits,
            seed=seed,
            scoring=scoring
        )
    else:
        raise ValueError(f"Unknown model_type '{model_type}', must be 'gp' or 'rf'.")

    print(f"[{model_type.upper()}] best R^2 (cv): {cv_search.best_score_:.3f}")
    print(f"[{model_type.upper()}] best params: {cv_search.best_params_}")

    return cv_search.best_estimator_
