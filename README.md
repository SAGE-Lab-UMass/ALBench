# Conda Env

Install dependencies for reproducibility.

```bash
conda env create -f environment.yml
conda activate GNN
pip install -r requirements.txt
```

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

2. Retrieval metrics:
    - Rank the property labels of the test set (ascending order for permeability, from more permeable to less permeable).

    - In each round of AL, use the trained model and the same acquisition function to retrieve samples from the test set, compute how many retrieved samples appearing in the top-$K$ ranked samples.
    
    - Retrieval rate: given the batch size $N$ in each round of AL, and the top-$K$ compounds related to the property ($N \geq K$)
    
        $Rtr = \frac{k}{N}$,

        where $k$ is the acquired amount of compounds from the top-$K$ compounds.

    - Enrichment Factor ($EF$):

        $EF = \frac{Rtr_{AL}}{Rtr_{Random}}$

3. GNN with AL
    - The current issue of GNN is that GNN embeddings always give a very high and stable performance in the AL process, which is because of the experimental design:
        - In each repetition, we split train and val sets, use the whole train set to train the GNN model.
        - Then we use the best GNN to generate embeddings for train, val, and test sets, use them as inputs for AL pipeline.
        - The AL process starts with an initial training set, which is only a part of the whole training set that used to train the GNN.

    - The problem is that we used the whole AL "pool" to train the GNN, so the model has seen all the samples in the pool, and it will encode some "remaining pool" information into the initial AL training set embeddings. It's a potential data leakage for AL.

    - Essentially, all the samples we acquired from the AL pool are unlabeled. We select them and then request label. Thus, letting the GNN encoder see the pool with label is a data leakage.

    - Redesign this experiment:
        - Train the GNN in each round of AL by using the sampled subset.
        - Now the initial sampling requires representations to do Kmeans clustering, which is not suitable for training GNN in each round, as an untrained GNN cannot generate embedding to do so. So I'll just randomly sample some training data for GNN's initial set.

4. Probably only using the initial training set to fine-tune foundation models.


# PostAL entropy selection
- finds next best compounds from a given list of compounds to label

# Run fusion levels entropy
- this file fuses multiple feature representsions together

# ActiveFusion tests for entropy vs chemical diversity (File: ActiveFusion_Case_study_with_Mtb_and_Enamine_catalog_datasets.ipynb)
- the Jupyter notebook file executed in colab performs statistical analyses between the activefusion top selected compounds and the rest of the pool (both Enamine catalog and the mycomembrane permeability training set)