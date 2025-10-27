# Current experimental design issues

1. We used `X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=500, random_state=seed)` to get 500 training samples to do cross-validation hyperparameter selection for a model. But subsequently, we used ` pool_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)` to split the training pool and test set, the test set here may have been selected in the 500 training samples in the previous hyperparameter selection.

2. The bottleneck of the long execution time is due to the cross-validation and GP model itself.

3. A better training framework needs to be designed. My current thought is:
    ```python
    # Hold out the test set first
    train_set, test_set = load_data(dataset, representation, split_type)

    # K-fold repetition
    # Return k best models in each fold
    # D_train -> k * (D_tr, D_val)
    # For each fold:
    #   Search hyperparameter grid on D_tr, evaluate on D_val
    #   Get the best model
    # Get k best models
    best_model_lists = k_fold_hyperparameter(model, train_set)

    results = []
    for best_model in best_model_lists:
        pipeline = ActiveLearningPipeline(best_model,
                                          acq_func,
                                          ...
        )
        history = run_pipeline(pipeline,
                               train_set,  # Active learning
                               test_set,  # Evaluation
                               ...
        )

        results.append({
            "fold": k,
            "model_type": ,
            "uq": ,
            "history": history,
        })
    ```