# Current experimental design issues

1. In short, **the test set wasn't held out, there's a potential data leakage issue**. We used `X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=500, random_state=seed)` to get 500 training samples to do cross-validation hyperparameter selection for a model. But subsequently, we used ` pool_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)` to split the training pool and test set, the test set here may have been selected in the 500 training samples in the previous hyperparameter selection.

2. The bottleneck of the long execution time is due to the cross-validation and GP model itself.

3. A better training framework needs to be designed. My current thought is:
    ```python
    # Hold out the test set first
    train_set, test_set = load_data(dataset, representation, split_type)

    # K-fold repetition
    # For fold in train_set:
    #   Search hyperparameter grid on D_tr, evaluate on D_val
    #   Get the best model
    #   Active learning on D_tr
    #   Test on the held-out test set

    results = []
    for k in fold:
        train, val = split(train_set)
        best_model = search_random_hyperparameter(train, val, grid)
        pipeline = ActiveLearningPipeline(best_model,
                                          acq_func,
                                          ...
        )
        history = run_pipeline(pipeline,
                               train,  # Active learning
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
