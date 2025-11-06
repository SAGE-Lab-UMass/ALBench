# Current experimental design

1. Training framework:
    ```python
    # Hold out the test set first
    builder = MoleculeDatasetBuilder(
                repr_1=args.repr_1,  # ecfp, rdkit, unimol, pending unimol_ft
                repr_2=args.repr_2,  # Default=None
                split="scaffold",
                val_ratio=0.2,
                seed=42,  # Fix the test set split
                molnet_name=args.dataset,
            )
    trainval_set, test_set = builder.build()

    # repetition
    results = []
    for r in range(args.repeats):
        seed = args.seed + r

        train_set, val_set = split_train_val(
            trainval_set,
            split="scaffold",
            val_ratio=0.2,
            seed=seed,
        )

        """
        Code block to return X_pool, y_pool, X_val, y_val, X_test, y_test
        Only repr_1:
            fixed representations (Fixed)
            pre-trained foundation model's embedding (FM)
            GNN embedding (GNN)
        repr_1 and repr_2:
            FM + Fixed
            GNN + Fixed
            GNN + FM
        """

        history = run_gp_active_learning(X_pool, y_pool, X_val, y_val,
                                         X_test, y_test, seed,
                                         strategy=args.uq,
                                         n_initial=args.init_train_size,
                                         n_iterations=args.iteration,
                                         n_batch=args.batch_size)
        summarize_single_history(history)

        results.append({
            "fold": k,
            "model_type": ,
            "uq": ,
            "history": history,
        })
    ```

2. To-do 1: add retrieval metrics:
    - Retrieval rate: given the batch size $N$ in each round of AL, and the top-$K$ compounds related to the property ($N \geq K$)
    
        $Rtr = \frac{k}{N}$,

        where $k$ is the acquired amount of compounds from the top-$K$ compounds.

    - Enrichment Factor ($EF$):

        $EF = \frac{Rtr_{AL}}{Rtr_{Random}}$

3. To-do 2: a foundation model fine-tuning pipeline with LoRA.
